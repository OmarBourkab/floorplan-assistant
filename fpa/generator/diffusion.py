"""Diffusion generator G(c(s), xi) for configurations B1-B4 (GPU).

Explicit sampling loop (DPM-Solver++, classifier-free guidance, optional
ControlNet residuals) instead of a diffusers pipeline class, so it works
with the tiny smoke-test models as well. Output is palette-snapped
(FR-GEN-05) and resized to the working canvas with nearest neighbour.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from fpa.generator.conditioning import Conditioning, render_condition
from fpa.generator.sd import load_components, load_lora, to_tensor
from fpa.palette import snap
from fpa.preprocessing.rasterize import Canvas


def majority_filter(lab: np.ndarray, k: int = 3) -> np.ndarray:
    """Each pixel takes the most frequent class in its k x k window. Removes
    the isolated speckles and one-pixel slivers of a wrong colour that a
    diffusion model leaves at room edges (each would otherwise become a tiny
    extra room); walls of >= 2 px survive a 3 x 3 window."""
    from fpa.palette import COLORS

    n = len(COLORS)
    counts = np.stack([cv2.boxFilter((lab == c).astype(np.float32), -1, (k, k), normalize=False,
                                     borderType=cv2.BORDER_REPLICATE) for c in range(n)])
    return counts.argmax(0).astype(lab.dtype)


class DiffusionGenerator:
    name = "diffusion"

    def __init__(self, cfg: dict, tiny: bool = False, device: str | None = None):
        dc = cfg["generator"]["diffusion"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.res = dc.get("resolution", 512 if not tiny else 64)
        self.steps, self.guidance = dc["steps"], dc["guidance_scale"]
        self.denoise = int(dc.get("denoise", 3))  # majority-filter size against colour speckles (1 = off)
        self.control_scale = float(dc.get("control_scale", 1.0))  # strength of the ControlNet guidance
        self.max_batch = max(1, int(dc.get("max_batch", 4)))  # plans per GPU pass; more are done in chunks
        self.mask_to_site = bool(dc.get("mask_to_site", False))  # clip the drawing to the site outline
        self.use_controlnet, self.use_parser = dc["use_controlnet"], dc["use_parser"]
        self.C = load_components(dc["base_model"], tiny=tiny, device=self.device, dtype=self.dtype,
                                 fp16_weights=self.device == "cuda")
        self.controlnet = None
        if self.use_controlnet and dc.get("controlnet_dir") and Path(dc["controlnet_dir"]).exists():
            from diffusers import ControlNetModel

            self.controlnet = ControlNetModel.from_pretrained(dc["controlnet_dir"], torch_dtype=self.dtype).to(self.device).eval()
        if dc.get("lora_dir") and Path(dc["lora_dir"]).exists():
            load_lora(self.C.unet, Path(dc["lora_dir"]))
        self.C.unet.to(self.dtype).eval()
        from diffusers import DPMSolverMultistepScheduler

        self.sched = DPMSolverMultistepScheduler.from_config(self.C.scheduler.config, algorithm_type="dpmsolver++")

    @torch.no_grad()
    def _embed(self, texts: list[str]) -> torch.Tensor:
        return self.C.text_encoder(self.C.tokenize(texts).to(self.device))[0].to(self.dtype)

    @torch.no_grad()
    def sample(self, cond: Conditioning, canvas: Canvas, n: int, seeds: list[int]) -> list[np.ndarray]:
        """n plans, generated in chunks of at most max_batch (8 GB GPU)."""
        out = []
        for i in range(0, n, self.max_batch):
            k = min(self.max_batch, n - i)
            out += self._sample(cond, canvas, k, seeds[i:i + k])
        return out

    def _sample(self, cond: Conditioning, canvas: Canvas, n: int, seeds: list[int]) -> list[np.ndarray]:
        prompt = cond.prompt() if self.use_parser or not getattr(cond, "raw_brief", None) else cond.raw_brief
        emb = self._embed([prompt] * n)
        unc = self._embed([""] * n)
        ctx = torch.cat([unc, emb])
        f = 2 ** (len(self.C.vae.config.block_out_channels) - 1)
        lat_hw = self.res // f
        lat = torch.stack([torch.randn((4, lat_hw, lat_hw), generator=torch.Generator().manual_seed(s)) for s in seeds[:n]])
        lat = lat.to(self.device, self.dtype) * self.sched.init_noise_sigma
        ccanvas = Canvas(self.res, canvas.ppm * self.res / canvas.size)
        cimg = None
        if self.controlnet is not None:
            c = render_condition(cond, ccanvas)
            cimg = to_tensor([c] * n, self.device).add(1).div(2).to(self.dtype)
            cimg = torch.cat([cimg, cimg])
        self.sched.set_timesteps(self.steps, device=self.device)
        for t in self.sched.timesteps:
            x = self.sched.scale_model_input(torch.cat([lat, lat]), t)
            kw = {}
            if cimg is not None:
                down, mid = self.controlnet(x, t, encoder_hidden_states=ctx, controlnet_cond=cimg, return_dict=False)
                if self.control_scale != 1.0:  # > 1: follow the guide image more strictly
                    down = [d * self.control_scale for d in down]
                    mid = mid * self.control_scale
                kw = {"down_block_additional_residuals": down, "mid_block_additional_residual": mid}
            eps = self.C.unet(x, t, encoder_hidden_states=ctx, **kw).sample
            eu, ec = eps.chunk(2)
            lat = self.sched.step(eu + self.guidance * (ec - eu), t, lat).prev_sample
        # decode one plan at a time: decoding the whole batch at once is the
        # most memory-hungry step and overflows an 8 GB GPU
        img = torch.cat([self.C.vae.decode(lat[i:i + 1] / self.C.vae_scale).sample.float().cpu() for i in range(lat.shape[0])])
        img = ((img.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).numpy().astype(np.uint8)
        del lat, x, eps
        if self.device == "cuda":
            torch.cuda.empty_cache()
        site = None
        if self.mask_to_site:
            from shapely.geometry import Polygon

            site = np.zeros((canvas.size, canvas.size), np.uint8)
            canvas.fill(site, Polygon(cond.boundary).buffer(0.15, join_style=2), 1)
        out = []
        for im in img:
            lab = majority_filter(snap(im), self.denoise) if self.denoise > 1 else snap(im)
            if lab.shape[0] != canvas.size:
                lab = cv2.resize(lab, (canvas.size, canvas.size), interpolation=cv2.INTER_NEAREST)
            if site is not None:  # nothing outside the site; balconies may hang 0.15 m over the line
                lab[site == 0] = 0
            out.append(lab)
        return out
