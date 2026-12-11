# Generative AI for Architectural Design Assistance

Implementation of the AIN 4312 project report (Omar Bourkab, Bahçeşehir University, 2026). A natural-language brief becomes validated, editable residential floor plans and 3D models:

```
brief ──► parser ──► spec (JSON) ──► layout prior + conditioning ──► generator (N=4)
                                                                        │
          ┌──────────── directives (Table 17), at most K=3 cycles ◄─────┤ violations
          ▼                                                             │
     vectorizer ──► rule engine (span · room size · load path · egress) ─┴─► validated plan
                                                                              │
                                    3D extrusion (+ optional voxel detailing) ◄┘
                                    DXF · OBJ/GLB · IFC4 export · web UI
```

![Example outputs](documentation/examples.png)

## What runs where

| Part | Status | Runs on |
|---|---|---|
| Data pipeline on ResPlan (15,140 plans, leak-free splits) | done, run | CPU |
| Rule-based brief parser + OpenAI-compatible / local 4-bit LLM backends | done, rule backend evaluated | CPU (LLM: your GPU or Ollama) |
| Layout prior, conditioning renderer, procedural generator B0 | done, evaluated | CPU |
| Vectorizer, rule engine, closed loop (Figure 4) | done, evaluated | CPU |
| 3D extrusion, DXF/OBJ/GLB/IFC export | done, evaluated | CPU |
| FastAPI service, SQLite storage, three.js web UI | done, tested | CPU |
| SD-v1 LoRA (stage 1) + ControlNet (stage 2) training, diffusion generator (B1–B4) | code done, **CPU smoke-tested with tiny models** | **your RTX 5070** |
| Voxel detailing 3D U-Net (optional, Eq. 12) | code done, smoke-tested | your GPU |

The GPU parts could not be trained in the build environment (no GPU, no access to Hugging Face). Every GPU script was executed end to end with randomly initialised miniature models (`--tiny`), so the code paths are verified; the real training is yours to run.

## Quick start (CPU, about 5 minutes)

All tasks run through `tasks.py`, which works the same on Windows PowerShell, macOS and Linux. On Linux/macOS, `make <task>` does the same thing.

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv          # Python 3.11+ (3.12/3.13 also work)
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python tasks.py data            # downloads ResPlan (~100 MB) and preprocesses 16,317 -> 15,140 plans (~2-5 min)
python tasks.py test            # 39 unit + contract tests (T1-T7)
python tasks.py serve           # open http://localhost:8000
```

macOS / Linux: the same, with `python3 -m venv .venv` and `source .venv/bin/activate`.

![Web UI](documentation/ui.png)

Try a brief such as *"A single-story 120 m² residence with three bedrooms, two bathrooms, an open-plan kitchen and living area, a balcony and a south-facing entrance."* You get ranked candidates, the plan with a violation overlay, the parsed specification, the validation report, an orbitable 3D model and DXF/OBJ/IFC downloads. To share a result, use `http://localhost:8000/ui/?job=<job id>`; to start a brief from a link, use `?brief=...&auto=1`.

Evaluation (writes `results/eval_procedural.json`): `python tasks.py eval`.

## Training on the RTX 5070 laptop (8 GB)

RTX 50-series cards (Blackwell) need PyTorch 2.7+ built for CUDA 12.8:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-gpu.txt
python tasks.py smoke-gpu           # 1 minute: every training script with tiny models
```

The base model (`stable-diffusion-v1-5/stable-diffusion-v1-5`) downloads from Hugging Face on first use.

1. **Debug run, 256 px** (about 1 hour): `python scripts/train_lora.py --out checkpoints/lora_debug --resolution 256 --max_steps 2000`
2. **Stage 1, LoRA, 512 px:** `python tasks.py train-lora` (rank 16, lr 1e-4, batch 2 × accumulation 8, fp16, gradient checkpointing, 8-bit AdamW, early stopping on the validation split)
3. **Stage 2, ControlNet, 512 px:** `python tasks.py train-controlnet` (lr 1e-5, batch 1 × accumulation 16). This is the tightest fit in 8 GB. If you run out of memory, use `--resolution 384` or `256`, or rent a 24 GB GPU for the final run (risk R5).
4. **Use it:** set `FPA_CONFIG=configs/diffusion.yaml` (PowerShell: `$env:FPA_CONFIG="configs/diffusion.yaml"`), run `python tasks.py serve`, and run the evaluation with `python tasks.py eval-diffusion`.
5. **Baselines (Table 19):** B1 = LoRA trained with `--raw_brief` and `use_parser/use_controlnet: false`; B2 = `use_controlnet: false`; B3 = the "single batch" numbers; B4 = the "closed loop" numbers (see `configs/diffusion.yaml`).

The 4-bit LLM (~5 GB) and the diffusion pipeline do not fit in 8 GB together. Use the default rule parser, or Ollama on the CPU (`parser.backend: openai`, `base_url: http://localhost:11434/v1`), or load them one after the other (Section 3.1.4).

## Results (test split, CPU, procedural generator B0)

| Measure | Result |
|---|---|
| Vectorizer mean IoU (300 real plans) | 0.979 (target ≥ 0.85) |
| Rule engine, detection of injected violations | 100% for span, room size, load path and egress |
| Closed loop: briefs validated within 3 cycles | 86.7% (100% of feasible briefs), vs 22% with one batch |
| Room counts / adjacency / area within ±10% (validated plans) | 100% / 100% / 100% |
| Parser: schema-valid / free-form briefs correct | 100% / 12 of 12 |
| DXF, OBJ, IFC validity | 100% |
| Time per brief, end to end (CPU) | 0.6 s median (target ≤ 30 s) |

91% of real ResPlan apartments break at least one default rule, mostly the 5 m span limit. See `documentation/results.md` for what that means and for every table.

## Repository

```
fpa/
  schema.py            data contracts (Spec, VectorPlan, Violation, ValidationReport)
  palette.py           fixed room-type palette, snapping
  preprocessing/       ResPlan loader (safe unpickler), scale calibration, rasterizer, spec/brief derivation
  parser/              rule parser, LLM backends (OpenAI-compatible, HF 4-bit), schema + retry
  generator/           layout prior + conditioning, procedural B0, SD/LoRA/ControlNet training + sampler
  geometry/            vectorizer (Phi), rule engine (R)
  loop.py              closed generation–validation loop, compliance score (Eq. 8), directives (Table 17)
  threed/              extrusion, voxelization, voxel detailing net (Eq. 12)
  export/              DXF, OBJ/GLB, IFC4 + validity checks
  api/                 FastAPI app + job runner / SQLite storage
ui/                    web UI (three.js r160 vendored, works offline)
tasks.py               cross-platform task runner (data, test, serve, eval, training)
scripts/               get_data, preprocess, train_lora, train_controlnet, train_detail_net, run_eval, render_examples
configs/               default.yaml (all thresholds of Table 13), diffusion.yaml
tests/                 unit/ and contract/ (T1-T7), hand-written free-form briefs
documentation/         issue_log.md (I-07..I-19), results.md, examples.png
```

## Deviations from the report

Details are in `documentation/issue_log.md`:

- **Dataset:** ResPlan (CC BY 4.0) is used instead of RPLAN/CubiCasa5K (I-07).
- **Bearing walls:** an interior wall counts as bearing when it is supported at both ends (I-10). The 50%-of-extent rule from the report is still available as `bearing_mode: extent_share`.
- **Span:** measured as the diameter of the largest inscribed circle, which equals Eq. (6) for rectangles (I-11).
- **Balconies:** they sit outside the structural footprint (I-12).
- **GPU:** an 8 GB GPU profile replaces the 16 GB one (I-18).

## Licences and credits

Data: ResPlan, Abouagour & Garyfallidis 2025, CC BY 4.0, non-endorsement. Viewer: three.js (MIT). The rule engine checks necessary, not sufficient, conditions. This is an early-design assistant, not a structural certification. Final designs require a licensed architect or engineer and the local building code.
#   f l o o r p l a n - a s s i s t a n t  
 