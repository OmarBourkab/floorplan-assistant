"""Latent diffusion components and the two-stage training (Sections 3.1.5,
5.5, 6.5-6.6): stage 1 LoRA on the U-Net attention layers, stage 2 ControlNet
with the backbone and LoRA frozen. Loss: noise prediction, Equation (9).

8 GB VRAM profile (RTX 5070 laptop): fp16 autocast, gradient checkpointing,
8-bit AdamW (bitsandbytes), batch 1-2 x gradient accumulation, VAE and text
encoder frozen in fp16. `--tiny` builds randomly initialised miniature models
so the whole script can be smoke-tested on a CPU without downloads.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


# ------------------------------------------------------------ components ---
@dataclass
class Components:
    vae: torch.nn.Module
    unet: torch.nn.Module
    text_encoder: torch.nn.Module
    tokenize: callable
    scheduler: object
    vae_scale: float
    tiny: bool


class HashTokenizer:
    """Stand-in tokenizer for --tiny smoke tests (no download)."""

    def __init__(self, vocab: int = 1000, length: int = 16):
        self.vocab, self.length = vocab, length

    def __call__(self, texts: list[str]) -> torch.Tensor:
        out = torch.zeros(len(texts), self.length, dtype=torch.long)
        for i, t in enumerate(texts):
            ids = [hash(w) % (self.vocab - 2) + 2 for w in t.lower().split()][: self.length]
            out[i, : len(ids)] = torch.tensor(ids)
        return out


def _pretrained(cls, base_model: str, subfolder: str, fp16_weights: bool, **kw):
    """Load a sub-model; with fp16_weights try the half-precision files first
    (about half the download), falling back to the full-precision ones."""
    if fp16_weights:
        try:
            return cls.from_pretrained(base_model, subfolder=subfolder, variant="fp16", torch_dtype=torch.float16, **kw)
        except Exception as e:  # repo without fp16 files
            print(f"[info] no fp16 variant for {subfolder} ({type(e).__name__}); loading full precision")
    return cls.from_pretrained(base_model, subfolder=subfolder, **kw)


def load_components(base_model: str, tiny: bool = False, device: str = "cuda", dtype=torch.float16,
                    fp16_weights: bool = False) -> Components:
    """fp16_weights=True is for inference only (smaller download); training
    keeps full-precision base weights so the LoRA gradients stay in fp32."""
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel

    if tiny:
        from transformers import CLIPTextConfig, CLIPTextModel

        torch.manual_seed(0)
        unet = UNet2DConditionModel(sample_size=32, in_channels=4, out_channels=4, layers_per_block=1,
                                    block_out_channels=(32, 64), down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                    up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=32,
                                    attention_head_dim=4, norm_num_groups=8)
        vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(32, 64),
                            down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                            norm_num_groups=8)
        te = CLIPTextModel(CLIPTextConfig(hidden_size=32, intermediate_size=37, num_attention_heads=4,
                                          num_hidden_layers=2, vocab_size=1000, max_position_embeddings=77))
        tok = HashTokenizer()
        sched = DDPMScheduler(num_train_timesteps=1000)
        return Components(vae.to(device), unet.to(device), te.to(device), tok, sched, 0.18215, True)
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    te = _pretrained(CLIPTextModel, base_model, "text_encoder", fp16_weights).to(device, dtype)
    vae = _pretrained(AutoencoderKL, base_model, "vae", fp16_weights).to(device, dtype)
    unet = _pretrained(UNet2DConditionModel, base_model, "unet", fp16_weights).to(device)
    sched = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

    def tokenize(texts):
        return tokenizer(texts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True,
                         return_tensors="pt").input_ids

    return Components(vae, unet, te, tokenize, sched, getattr(vae.config, "scaling_factor", 0.18215), False)


def add_lora(unet, rank: int = 16):
    from peft import LoraConfig

    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    return [p for p in unet.parameters() if p.requires_grad]


def save_lora(unet, out: Path, rank: int):
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(unet).items()}
    save_file(sd, str(out / "unet_lora.safetensors"))
    (out / "lora_config.json").write_text(json.dumps({"rank": rank, "alpha": rank, "targets": LORA_TARGETS}), encoding="utf-8")


def load_lora(unet, path: Path):
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    cfg = json.loads((Path(path) / "lora_config.json").read_text(encoding="utf-8"))
    add_lora(unet, cfg["rank"])
    set_peft_model_state_dict(unet, load_file(str(Path(path) / "unet_lora.safetensors")))
    unet.requires_grad_(False)
    return unet


def save_controlnet(controlnet, out: Path, fp16: bool = True):
    """Save in diffusers format; fp16 halves the file (~720 MB instead of
    ~1.4 GB for SD-v1) so it is quicker to download. Loading with
    ControlNetModel.from_pretrained(..., torch_dtype=...) casts as needed."""
    if not fp16:
        controlnet.save_pretrained(out)
        return
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    controlnet.save_config(out)
    save_file({k: v.detach().to(torch.float16).cpu().contiguous() for k, v in controlnet.state_dict().items()},
              str(out / "diffusion_pytorch_model.safetensors"))


def to_tensor(imgs: list[np.ndarray], device) -> torch.Tensor:
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    return x.to(device)


# --------------------------------------------------------------- training ---
def make_optimizer(params, lr: float, use_8bit: bool):
    if use_8bit:
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
        except Exception as e:  # pragma: no cover
            print(f"[warn] 8-bit AdamW unavailable ({e}); using torch AdamW")
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.01)


def cosine_lr(step: int, warmup: int, total: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def train(stage: str, args) -> dict:
    """stage = 'lora' (stage 1) or 'controlnet' (stage 2)."""
    from fpa.config import seed_everything
    from fpa.generator.dataset import PlanDataset

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    amp = device == "cuda"
    dt = torch.float16 if amp else torch.float32
    C = load_components(args.base_model, tiny=args.tiny, device=device, dtype=dt)
    C.vae.requires_grad_(False)
    C.text_encoder.requires_grad_(False)
    if stage == "lora":
        params = add_lora(C.unet, args.rank)
        trainable = C.unet
        controlnet = None
    else:
        from diffusers import ControlNetModel

        # ControlNet is a trainable copy of the *base* encoder (initialised
        # before the LoRA layers are attached); the LoRA-adapted backbone is frozen.
        kw = {"conditioning_embedding_out_channels": (16, 32)} if args.tiny else {}
        if getattr(args, "init_controlnet", None):
            # continue from an already trained ControlNet (fine-tuning, e.g.
            # on the rule-compliant plans only) with a fresh optimizer
            controlnet = ControlNetModel.from_pretrained(args.init_controlnet, torch_dtype=torch.float32).to(device)
            print(f"[controlnet] starting from {args.init_controlnet}", flush=True)
        else:
            controlnet = ControlNetModel.from_unet(C.unet, **kw).to(device)
        if args.lora_dir:
            load_lora(C.unet, Path(args.lora_dir))
        C.unet.requires_grad_(False)
        if amp:
            # 8 GB GPUs: the frozen parts (U-Net with its LoRA, text encoder,
            # VAE) only run forward, so they are kept in fp16 (~2 GB less);
            # the trainable ControlNet stays fp32 for stable optimiser updates.
            for m in (C.unet, C.text_encoder, C.vae):
                m.to(dtype=torch.float16)
            if device == "cuda":
                torch.cuda.empty_cache()
        controlnet.train()
        params = list(controlnet.parameters())
        trainable = controlnet
    if args.grad_ckpt and hasattr(trainable, "enable_gradient_checkpointing"):
        trainable.enable_gradient_checkpointing()
        if stage == "controlnet":
            C.unet.enable_gradient_checkpointing()
    n_train = sum(p.numel() for p in params)
    print(f"[{stage}] device={device} trainable params={n_train / 1e6:.2f}M")
    opt = make_optimizer(params, args.lr, args.use_8bit and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    only = {"train": None, "val": None}
    if getattr(args, "only_ids", None):
        sel = json.loads(Path(args.only_ids).read_text(encoding="utf-8"))
        only = {k: set(sel[k]) for k in ("train", "val")}
        print(f"[{stage}] training only on the plans listed in {args.only_ids}: "
              f"{len(only['train'])} train / {len(only['val'])} val", flush=True)
    train_ds = PlanDataset(args.data, "train", size=args.resolution, limit=args.limit, train=True, seed=args.seed,
                           tau=args.tau, ids=only["train"])
    val_ds = PlanDataset(args.data, "val", size=args.resolution, limit=args.val_limit, train=False, ids=only["val"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    best, bad, step = float("inf"), 0, 0
    rng = random.Random(args.seed)
    t0 = time.time()
    t_prev = 0.0  # seconds trained in earlier sessions
    resume_path = out / "resume.pt"

    def trainable_state():
        if stage == "lora":
            from peft.utils import get_peft_model_state_dict

            return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(C.unet).items()}
        return {k: v.detach().cpu() for k, v in controlnet.state_dict().items()}

    def save_resume():
        """Everything needed to continue: weights, optimizer, scaler, counters,
        RNG states. Written to a temp file first, so an interrupted save never
        corrupts the previous checkpoint."""
        tmp = resume_path.with_suffix(".tmp")
        torch.save({"stage": stage, "step": step, "best": best, "bad": bad, "log": log,
                    "seconds": t_prev + time.time() - t0, "weights": trainable_state(),
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": rng.getstate(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp)
        tmp.replace(resume_path)
        print(f"  [checkpoint] step {step} saved to {resume_path}", flush=True)

    if args.resume and resume_path.exists():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st["stage"] != stage:
            raise SystemExit(f"{resume_path} belongs to stage {st['stage']}, not {stage}")
        if stage == "lora":
            from peft.utils import set_peft_model_state_dict

            set_peft_model_state_dict(C.unet, st["weights"])
        else:
            controlnet.load_state_dict(st["weights"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        step, best, bad, log, t_prev = st["step"], st["best"], st["bad"], st["log"], st["seconds"]
        rng.setstate(st["rng"])
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"[{stage}] resumed at step {step} (best val {best:.4f}, {t_prev / 3600:.2f} h trained before)", flush=True)
    elif args.resume:
        print(f"[{stage}] no checkpoint at {resume_path}, starting from scratch", flush=True)
    deadline = t0 + args.max_hours * 3600 if args.max_hours else None
    stopped_for_time = False

    def batch_loss(items, train_mode=True):
        prompts = [it["brief"] if args.raw_brief else it["prompt"] for it in items]
        with torch.no_grad():
            ids = C.tokenize(prompts).to(device)
            emb = C.text_encoder(ids)[0].to(dt)
            x = to_tensor([it["target"] for it in items], device).to(dt)
            z0 = C.vae.encode(x).latent_dist.sample() * C.vae_scale
        noise = torch.randn_like(z0)
        t = torch.randint(0, C.scheduler.config.num_train_timesteps, (z0.shape[0],), device=device).long()
        zt = C.scheduler.add_noise(z0, noise, t)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            if controlnet is None:
                pred = C.unet(zt, t, encoder_hidden_states=emb).sample
            else:
                cond = to_tensor([it["cond"] for it in items], device).add(1).div(2).to(dt)  # [0,1]
                down, mid = controlnet(zt, t, encoder_hidden_states=emb, controlnet_cond=cond, return_dict=False)
                pred = C.unet(zt, t, encoder_hidden_states=emb, down_block_additional_residuals=down,
                              mid_block_additional_residual=mid).sample
            return F.mse_loss(pred.float(), noise.float())  # Eq. (9)

    order = list(range(len(train_ds)))
    while step < args.max_steps:
        rng.shuffle(order)
        for i in range(0, len(order) - args.batch_size + 1, args.batch_size):
            items = [train_ds[j] for j in order[i:i + args.batch_size]]
            loss = batch_loss(items) / args.grad_accum
            scaler.scale(loss).backward()
            if (i // args.batch_size + 1) % args.grad_accum:
                continue
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, args.warmup, args.max_steps, args.lr)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                print(f"step {step} loss {loss.item() * args.grad_accum:.4f} {t_prev + time.time() - t0:.0f}s", flush=True)
            if step % args.val_every == 0 or step == args.max_steps:
                trainable.eval()
                torch.manual_seed(0)
                with torch.no_grad():
                    vl = float(np.mean([batch_loss([val_ds[j]]).item() for j in range(len(val_ds))]))
                trainable.train()
                log.append({"step": step, "val_loss": vl, "s": round(t_prev + time.time() - t0, 1)})
                print(f"  val_loss {vl:.4f}", flush=True)
                if vl < best:
                    best, bad = vl, 0
                    if stage == "lora":
                        save_lora(C.unet, out, args.rank)
                    else:
                        save_controlnet(controlnet, out, fp16=args.save_fp16)
                else:
                    bad += 1
                    if bad >= args.patience:
                        print("early stopping")
                        step = args.max_steps
            if args.ckpt_every and step % args.ckpt_every == 0 and step < args.max_steps:
                save_resume()
            if deadline and time.time() > deadline and step < args.max_steps:
                print(f"time limit of {args.max_hours} h reached at step {step}; rerun with --resume to continue", flush=True)
                stopped_for_time = True
                break
            if step >= args.max_steps:
                break
        if stopped_for_time:
            break
    save_resume()
    summary = {"stage": stage, "best_val_loss": best, "steps": step, "finished": step >= args.max_steps,
               "trainable_M": round(n_train / 1e6, 3), "seconds": round(t_prev + time.time() - t0, 1),
               "log": log, "args": vars(args)}
    (out / "train_log.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return summary


def add_train_args(ap):
    ap.add_argument("--data", default="data/processed/plans.jsonl")
    ap.add_argument("--base_model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resolution", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=20000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="subset of training plans")
    ap.add_argument("--val_limit", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tau", type=float, default=0.1, help="seed jitter fraction, Eq. (11)")
    ap.add_argument("--raw_brief", action="store_true", help="train on raw briefs (baseline B1)")
    ap.add_argument("--no_8bit", dest="use_8bit", action="store_false")
    ap.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--tiny", action="store_true", help="random miniature models, CPU smoke test")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/resume.pt if it exists")
    ap.add_argument("--ckpt_every", type=int, default=200, help="save a resume checkpoint every N optimizer steps")
    ap.add_argument("--max_hours", type=float, default=None, help="stop cleanly (with a checkpoint) after N hours")
    ap.add_argument("--fp32_controlnet", dest="save_fp16", action="store_false", help="save ControlNet in fp32 (2x larger)")
    ap.add_argument("--only_ids", default=None, help="JSON {train: [ids], val: [ids]}: train only on these plans "
                    "(scripts/find_feasible.py writes data/processed/feasible_ids.json)")
    ap.add_argument("--init_controlnet", default=None, help="start from this trained ControlNet folder (fine-tuning)")
    return ap
