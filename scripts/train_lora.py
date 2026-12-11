"""Stage 1 (WBS 4.2, weeks 4-5): LoRA adaptation of the SD-v1 U-Net to
palette-coded floor plans with text prompts.

RTX 5070 laptop (8 GB):
    python scripts/train_lora.py --out checkpoints/lora --resolution 512 --batch_size 2 --grad_accum 8
Debug at 256 px first:  --resolution 256 --max_steps 2000
Baseline B1 (raw briefs as prompts): add --raw_brief --out checkpoints/lora_b1
CPU smoke test (no download):
    python scripts/train_lora.py --tiny --cpu --out runs/smoke/lora --resolution 64 --max_steps 4 \
        --batch_size 2 --grad_accum 1 --val_every 2 --limit 8 --val_limit 2 --log_every 1 --warmup 1
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.generator.sd import add_train_args, train  # noqa: E402

if __name__ == "__main__":
    ap = add_train_args(argparse.ArgumentParser())
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    s = train("lora", a)
    print(json.dumps({k: v for k, v in s.items() if k != "log"}, indent=1, default=str))
