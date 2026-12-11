"""Stage 2 (WBS 4.2, weeks 6-7): ControlNet on boundary + room-seed
conditioning, backbone and LoRA frozen, seed jitter tau = 0.1 (Eq. 11).

RTX 5070 laptop (8 GB). ControlNet (~0.36 B trainable params) is the tightest
fit; keep fp16 + gradient checkpointing + 8-bit AdamW, batch 1:
    python scripts/train_controlnet.py --lora_dir checkpoints/lora --out checkpoints/controlnet \
        --resolution 512 --batch_size 1 --grad_accum 16 --lr 1e-5 --max_steps 30000
If you run out of memory: --resolution 384 (or 256), or rent a 24 GB GPU for
the final run (risk R5).
CPU smoke test:
    python scripts/train_controlnet.py --tiny --cpu --lora_dir runs/smoke/lora --out runs/smoke/controlnet \
        --resolution 64 --max_steps 4 --batch_size 2 --grad_accum 1 --val_every 2 --limit 8 --val_limit 2 --log_every 1 --warmup 1
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.generator.sd import add_train_args, train  # noqa: E402

if __name__ == "__main__":
    ap = add_train_args(argparse.ArgumentParser())
    ap.add_argument("--lora_dir", default="checkpoints/lora")
    ap.add_argument("--lr", type=float, default=1e-5)
    a = ap.parse_args()
    a.rank = None
    s = train("controlnet", a)
    print(json.dumps({k: v for k, v in s.items() if k != "log"}, indent=1, default=str))
