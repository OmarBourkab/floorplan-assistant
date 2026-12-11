"""Cross-platform task runner (works on Windows PowerShell, macOS, Linux).

    python tasks.py data             # download ResPlan + preprocess + few-shot examples + SLM parser data
    python tasks.py test             # 70 unit + contract tests
    python tasks.py serve            # web UI at http://localhost:8000
    python tasks.py eval             # evaluation with the procedural generator (CPU)
    python tasks.py smoke-gpu        # tiny CPU smoke test of every GPU training script
    python tasks.py train-lora       # stage 1 on the RTX 5070 (8 GB), 3000 steps
    python tasks.py train-controlnet # stage 2 on the RTX 5070 (8 GB), 5000 steps
    python tasks.py eval-diffusion   # B3/B4 evaluation after training
    python tasks.py find-feasible              # ids of the training plans that pass every rule
    python tasks.py train-controlnet-feasible  # fine-tune the ControlNet on those plans only (Option A)
    python tasks.py eval-diffusion-feasible    # evaluate it -> results/feasible/
    python tasks.py eval-diffusion-budget      # same model, 5 rounds x 8 plans per brief -> results/feasible_budget/
    python tasks.py train-slm        # fine-tune the small-language-model parser (Qwen2.5-0.5B + LoRA)
    python tasks.py eval-parser      # rules vs off-the-shelf SLM vs fine-tuned SLM
    python tasks.py pack-colab       # zip the code for Google Colab (notebooks/colab_train.ipynb)

Extra arguments are passed through, e.g.
    python tasks.py train-lora --resolution 256 --max_steps 2000
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
SMOKE = ["--tiny", "--cpu", "--resolution", "64", "--max_steps", "4", "--batch_size", "2", "--grad_accum", "1",
         "--val_every", "2", "--limit", "8", "--val_limit", "2", "--log_every", "1", "--warmup", "1"]

TASKS: dict[str, list[list[str]]] = {
    "data": [[PY, "scripts/get_data.py"],
             [PY, "scripts/preprocess.py", "--resplan", "data/raw/ResPlan.pkl", "--splits", "data/raw/split.json"],
             [PY, "scripts/make_fewshot.py"],
             [PY, "scripts/make_slm_data.py"]],
    "test": [[PY, "-m", "pytest", "-q", "tests"]],
    "serve": [[PY, "-m", "uvicorn", "fpa.api.app:app", "--port", "8000"]],
    "eval": [[PY, "scripts/run_eval.py", "--n", "300", "--generator", "procedural", "--out", "results"]],
    "smoke-gpu": [[PY, "scripts/train_lora.py", *SMOKE, "--out", "runs/smoke/lora"],
                  [PY, "scripts/train_controlnet.py", *SMOKE, "--lora_dir", "runs/smoke/lora", "--out", "runs/smoke/controlnet"],
                  [PY, "scripts/train_detail_net.py", "--tiny", "--out", "runs/smoke/detail_net.pt"],
                  [PY, "scripts/train_slm.py", "--tiny", "--cpu", "--limit", "64", "--max_steps", "4", "--batch_size", "8",
                   "--val_every", "2", "--log_every", "1", "--val_em", "2", "--out", "runs/smoke/slm"]],
    "train-lora": [[PY, "scripts/train_lora.py", "--out", "checkpoints/lora", "--resolution", "512",
                    "--batch_size", "2", "--grad_accum", "8", "--max_steps", "3000"]],
    "train-controlnet": [[PY, "scripts/train_controlnet.py", "--lora_dir", "checkpoints/lora", "--out", "checkpoints/controlnet",
                          "--resolution", "512", "--batch_size", "1", "--grad_accum", "16", "--max_steps", "5000"]],
    "find-feasible": [[PY, "scripts/find_feasible.py"]],
    "train-controlnet-feasible": [[PY, "scripts/train_controlnet.py", "--lora_dir", "checkpoints/lora",
                                   "--init_controlnet", "checkpoints/controlnet",
                                   "--only_ids", "data/processed/feasible_ids.json", "--out", "checkpoints/controlnet_feasible",
                                   "--resolution", "384", "--batch_size", "1", "--grad_accum", "16",
                                   "--max_steps", "1500", "--warmup", "100", "--val_every", "250"]],
    "eval-diffusion-feasible": [[PY, "scripts/run_eval.py", "--n", "100", "--n_briefs", "30", "--n_storeys", "6",
                                 "--generator", "diffusion", "--config", "configs/diffusion_feasible.yaml",
                                 "--out", "results/feasible"]],
    "eval-diffusion-budget": [[PY, "scripts/run_eval.py", "--n", "100", "--n_briefs", "30", "--skip_storeys",
                               "--generator", "diffusion", "--config", "configs/diffusion_feasible_budget.yaml",
                               "--out", "results/feasible_budget"]],
    "slm-data": [[PY, "scripts/make_slm_data.py"]],
    "train-slm": [[PY, "scripts/train_slm.py", "--out", "checkpoints/slm"]],
    "eval-parser": [[PY, "scripts/eval_parser.py", "--backends", "rules,slm_base,slm_ft"]],
    "pack-colab": [[PY, "scripts/pack_for_colab.py"]],
    "eval-diffusion": [[PY, "scripts/run_eval.py", "--n", "300", "--generator", "diffusion",
                        "--config", "configs/diffusion.yaml", "--out", "results"]],
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        print(__doc__)
        return 1
    name, extra = sys.argv[1], sys.argv[2:]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    steps = TASKS[name]
    for i, cmd in enumerate(steps):
        if extra and i == len(steps) - 1:
            cmd = cmd + extra
        print(">", " ".join(cmd), flush=True)
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        if rc != 0:
            print(f"step failed with exit code {rc}")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
