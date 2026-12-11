"""Small language model (SLM) parser backend.

Turning a brief into the room program is a narrow extraction task, so a small
instruct model (0.5-1.5B parameters) is enough once it is fine-tuned on
brief -> JSON pairs (scripts/make_slm_data.py, scripts/train_slm.py). It runs
on a CPU in well under a second per brief, or on the GPU next to the
diffusion model.

- Off the shelf (adapter_dir None): the base instruct model with the few-shot
  prompt of fpa/parser/llm.py.
- Fine-tuned: the LoRA adapter is merged into the base model; the short
  SLM_SYSTEM instruction is used without few-shot examples (the format is
  learned).

Both go through the same schema validation and retry loop as every LLM
backend (fpa.parser.llm.llm_extract).
"""
from __future__ import annotations

from pathlib import Path
import os

# transformers >= 5 loads optional "hub kernels" (Liger, needs Triton) by
# default; Triton does not exist for Windows, so they are switched off.
os.environ.setdefault("USE_HUB_KERNELS", "NO")


def pick_device(device: str | None = None) -> str:
    import torch

    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class SLMChat:
    def __init__(self, base_model: str, adapter_dir: str | None = None, device: str | None = None,
                 max_new_tokens: int = 160):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from fpa.parser.llm import SLM_SYSTEM, SYSTEM

        self.device = pick_device(device)
        ad = Path(adapter_dir) if adapter_dir else None
        if ad is not None and not (ad / "adapter_config.json").exists():
            raise FileNotFoundError(f"no LoRA adapter in {ad}: train it with scripts/train_slm.py "
                                    f"or set parser.slm.adapter_dir: null for the off-the-shelf model")
        # a --tiny smoke-test run saves its own random base model next to the adapter
        if ad is not None and (ad / "base" / "config.json").exists():
            base_model = str(ad / "base")
        tok_src = str(ad) if ad is not None and (ad / "tokenizer_config.json").exists() else base_model
        self.tok = AutoTokenizer.from_pretrained(tok_src)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
        if ad is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(ad)).merge_and_unload()
        self.model = model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens
        self.fewshot = ad is None
        self.system = SYSTEM if ad is None else SLM_SYSTEM
        self.name = f"{Path(base_model).name}{' + LoRA' if ad is not None else ''}"

    def __call__(self, messages: list[dict]) -> str:
        import torch

        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        ids = (ids["input_ids"] if not isinstance(ids, torch.Tensor) else ids).to(self.device)  # transformers 4 / 5
        with torch.no_grad():
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                                      do_sample=False, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
