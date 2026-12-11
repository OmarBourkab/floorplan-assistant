<div align="center">

# 🏠 Floor Plan Assistant

### Generative AI for Architectural Design Assistance

**Type a brief. Get a structurally checked floor plan, a 3D model and CAD/BIM files.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20%7C%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![Diffusers](https://img.shields.io/badge/Stable%20Diffusion%201.5-LoRA%20%2B%20ControlNet-FFD21E)
![SLM](https://img.shields.io/badge/SLM-Qwen2.5--0.5B%20%2B%20LoRA-7B61FF)
![FastAPI](https://img.shields.io/badge/FastAPI-three.js%20UI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-70%20passing-brightgreen)
![Data](https://img.shields.io/badge/data-ResPlan%20CC%20BY%204.0-lightgrey)

<img src="documentation/demo_main.png" alt="Web UI: a validated two-storey home with floor tabs, 3D model and the parsed brief" width="900">

*AIN 4312 project · Omar Bourkab · Bahçeşehir University · 2026*

</div>

---

## Table of contents

- [Why this project](#why-this-project)
- [Key features](#key-features)
- [How it works](#how-it-works)
- [Results](#results)
- [Demo](#demo)
- [Getting started](#getting-started)
- [Using the app](#using-the-app)
- [Training the models](#training-the-models)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Troubleshooting (Windows)](#troubleshooting-windows)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Licence and credits](#licence-and-credits)

---

## Why this project

Architects spend a lot of time on early floor plans: sketch a layout, check it, redraw it, and repeat for every option. Generative image models promise a shortcut, but they learn how a plan **looks**, not how a building **stands**. In the ResPlan dataset used here, **88% of real apartments break at least one basic structural rule**, mostly a 5 m clear-span limit. A model trained on that data learns to break the rules too.

This project puts a **rule engine inside the generation loop**. Every plan is vectorized and checked. Plans that fail are regenerated with targeted fixes, and **an invalid plan is never shown to the user**.

> **Research question:** can a generative pipeline return only structurally valid floor plans from a plain-text brief?

## Key features

| | Feature | What it does |
|---|---|---|
| 🔁 | **Closed generate → validate → regenerate loop** | N candidates per cycle, up to K cycles. Violations become directives for the next attempt. |
| 🧠 | **Small language model parser** | A fine-tuned 0.5B model (Qwen2.5 + LoRA) turns free text into a room program. It runs offline, next to the diffusion model on an 8 GB GPU. |
| 🎨 | **Two generators** | A trained **Stable Diffusion 1.5 + LoRA + ControlNet** model, and a fast **procedural** generator as a baseline. |
| 📐 | **Structural rule engine** | Span ≤ 5 m, minimum room size, load path, egress and vertical alignment for multi-storey homes. |
| 🏢 | **Multi-storey homes** | One to three floors on one footprint, with a shared stair core and walls stacked on walls. |
| ✏️ | **Editable plans** | Drag a wall or change a room type in the browser. The server re-checks the plan before you save it. |
| 🧊 | **3D and CAD/BIM export** | An orbitable 3D model plus **DXF**, **OBJ/GLB** and **IFC4** files (one `IfcBuildingStorey` per floor). |
| 💻 | **Runs on a laptop** | Training and inference fit in 8 GB of VRAM (RTX 5070 laptop GPU). The app works fully offline. |

## How it works

```mermaid
flowchart LR
    A["📝 Text brief"] --> B["🧠 SLM parser<br/>Qwen2.5-0.5B + LoRA"]
    B --> C["📋 Room program<br/>rooms · areas · adjacency · floors"]
    C --> D["🎨 Generator<br/>SD 1.5 + ControlNet<br/>or procedural"]
    D --> E["📐 Vectorizer<br/>pixels → walls & rooms"]
    E --> F{"✅ Rule engine<br/>span · size · load path<br/>egress · vertical"}
    F -- "fails: directives<br/>(N × K attempts)" --> D
    F -- "passes" --> G["🧊 3D model<br/>DXF · OBJ · IFC"]
```

| Stage | Module | Details |
|---|---|---|
| Parser | `fpa/parser/` | Rule-based parser, **fine-tuned SLM** (`slm.py`), and OpenAI-compatible or 4-bit local LLM backends. The output is validated against a JSON schema and retried if needed. |
| Layout prior | `fpa/generator/` | Builds the site outline and room hints that condition the generator. |
| Generator | `fpa/generator/` | `diffusion.py`: SD 1.5 + LoRA + ControlNet sampler, with batching and a majority filter. `procedural.py`: the deterministic baseline B0. |
| Vectorizer | `fpa/geometry/vectorize.py` | Converts the segmentation image into a vector plan of walls, rooms and doors. Mean IoU 0.974 on real plans. |
| Rule engine | `fpa/geometry/` | Five checks, each reporting the exact location of a violation. |
| Loop | `fpa/loop.py` | Ranks candidates by compliance, turns violations into directives, and regenerates. |
| Storeys | `fpa/building.py` | Generates each floor on top of the validated floor below and re-checks edits. |
| 3D and export | `fpa/threed/`, `fpa/export/` | Extrusion, stairs, DXF, OBJ/GLB and a pure-Python IFC4 writer. |
| App | `fpa/api/`, `ui/` | FastAPI service with SQLite job storage, and a three.js web UI with floor tabs and an edit mode. |

## Results

All numbers come from `scripts/run_eval.py` on the ResPlan test split. 95% bootstrap confidence intervals are in brackets. Full tables are in [`documentation/results.md`](documentation/results.md), and raw JSON is in `results/`.

### Rule engine and back end

| Measure | Result |
|---|---|
| Vectorizer mean IoU (300 real plans) | **0.974** [0.967, 0.980] |
| Injected violations detected (span, room size, load path, egress) | **100%** for every type |
| Plans shown to the user that pass every rule | **100%** |
| DXF / OBJ / IFC files valid | **100%** |

### Learned generator: diffusion model (30 briefs, RTX 5070 laptop)

| Configuration | Briefs validated |
|---|---|
| First ControlNet, trained on all plans | 0% |
| ControlNet fine-tuned on the 1,852 rule-compliant plans, one batch | 16.7% |
| + closed loop (default budget) | 36.7% [20, 53] |
| **+ larger loop budget (8 candidates × 5 cycles)** | **80.0% [63, 93]** |

The model starts at 0% because it learned from rule-breaking data. Filtering the training data and adding the closed loop bring it to **80%**, at a median of **39 s per brief**. On validated plans, 83% keep the requested room adjacencies and 63% are within 10% of the requested area.

### Procedural generator (baseline B0, CPU)

| Measure | Result |
|---|---|
| Briefs validated with the closed loop (150 briefs) | **87.3%** [82.0, 92.0], vs 24.0% with one batch |
| Multi-storey homes validated (51 briefs, 2–3 floors) | **98.0%** [94.1, 100], vs 25.5% with one batch |
| Upper-floor bearing walls carried by a wall below | **100%** |
| Median time per brief | **0.47 s** (0.63 s with storeys) |

### Parser: small language model vs keyword rules

Exact match on the full room program (bedrooms, bathrooms, balconies, storage, area ±2%, entrance, storeys, open plan):

| Parser | Seen phrasing | **New phrasing** | Free-form (1 storey) | Free-form (storeys) | Latency |
|---|---|---|---|---|---|
| Keyword rules | 100% | 16.5% | 100% | 83.3% | ~0 ms |
| SLM, off the shelf (few-shot) | 26.5% | 24.0% | 16.7% | 33.3% | 3.5 s |
| **SLM, fine-tuned (17 min)** | **100%** | **59.5%** | **91.7%** | **83.3%** | 2.2 s |

The fine-tuned SLM parses **3.6× more unseen phrasings** than the keyword rules. Most remaining misses are rare terms such as "box room", "loggia" or "kitchen and living as one space".

## Demo

<table>
<tr>
<td width="55%"><img src="documentation/demo_storeys.png" alt="Three-storey home with stacked 3D building"><br><sub><b>Multi-storey:</b> one tab per floor and a stacked 3D building.</sub></td>
<td width="45%"><img src="documentation/demo_edit.png" alt="Edit mode: a wall is moved and the plan is re-checked"><br><sub><b>Edit mode:</b> drag a wall and the rules re-check the plan live.</sub></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="documentation/diffusion_sample.png" alt="Diffusion output next to its vectorized plan" width="512"><br><sub><b>Diffusion model:</b> raw output (left) and the vectorized plan the rule engine checks (right).</sub></td>
</tr>
</table>

## Getting started

### Requirements

- Python **3.11**
- Disk space for the dataset (about 100 MB download) and, if you train the models, about 6 GB more
- Optional: an NVIDIA GPU with **8 GB+ VRAM** for the diffusion model and SLM training. RTX 50-series cards need PyTorch built for CUDA 12.8.

### Installation

```powershell
git clone https://github.com/OmarBourkab/floorplan-assistant.git
cd floorplan-assistant

py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1               # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the GPU parts (diffusion model, SLM parser):

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
```

### Prepare the data and run the app (CPU, about 10 minutes)

```powershell
python tasks.py data     # downloads ResPlan and preprocesses 16,317 → 15,649 plans, plus the SLM training data
python tasks.py test     # 70 unit and contract tests
python tasks.py serve    # open http://localhost:8000
```

All tasks go through `tasks.py`, which works the same on Windows, macOS and Linux. Run `python tasks.py` with no task to list them all.

## Using the app

1. Type a brief, for example:
   > *"A two-storey 150 m² house with three bedrooms, two bathrooms, an open-plan kitchen and living area, and a balcony."*
2. Click **Generate**. You get ranked candidates, the plan with any violations highlighted, the parsed room program, the validation report, a 3D model, and DXF/OBJ/IFC downloads.
3. Switch floors with the **floor tabs**. The bearing walls of the floor below show as dashed red lines.
4. Click **Edit plan** to drag walls (snapped to 5 cm) or change room types. Every change is re-checked on the server. **Save as new plan** stores the edit when it passes all rules.

Write the number of floors in the brief ("three-storey", "two floors", "duplex"). Living spaces go on the ground floor and bedrooms go upstairs.

**Choosing the generator.** The default config uses the procedural generator. To use the trained diffusion model:

```powershell
$env:FPA_CONFIG = "configs/diffusion_feasible_budget.yaml"
python tasks.py serve
```

**Side-by-side comparison.** Run both generators at once on different ports:

```powershell
# Terminal 1: diffusion model
$env:FPA_CONFIG = "configs/diffusion_feasible_budget.yaml"
python -m uvicorn fpa.api.app:app --port 8000

# Terminal 2: procedural generator
Remove-Item Env:FPA_CONFIG -ErrorAction SilentlyContinue
python -m uvicorn fpa.api.app:app --port 8001
```

**Links.** Share a result with `http://localhost:8000/ui/?job=<job id>`, or start a brief from a link with `?brief=...&auto=1`.

## Training the models

Training was done on a single **RTX 5070 laptop GPU (8 GB)**. Trained weights are not stored in this repository because of their size.

| Step | Command | Time (RTX 5070) |
|---|---|---|
| 0. Smoke test of every training script | `python tasks.py smoke-gpu` | ~1 min |
| 1. Stage 1: SD 1.5 LoRA, 512 px | `python tasks.py train-lora` | ~3.4 h |
| 2. Stage 2: ControlNet, 384 px | `python tasks.py train-controlnet --max_steps 3000 --resolution 384` | ~5 h |
| 3. Find the rule-compliant training plans | `python tasks.py find-feasible` | minutes |
| 4. Fine-tune the ControlNet on those plans | `python tasks.py train-controlnet-feasible` | ~2.8 h |
| 5. SLM parser: Qwen2.5-0.5B + LoRA | `python tasks.py train-slm` | ~17 min |

The Stable Diffusion and Qwen base models download from Hugging Face on first use. All training scripts accept `--resume`, `--max_hours` and `--ckpt_every`, so you can stop and continue a run.

**Fitting into 8 GB of VRAM.** Frozen weights are kept in half precision during ControlNet training, the ControlNet runs at 384 px, images are decoded one at a time, and sampling is chunked (`max_batch: 4`).

## Evaluation

| Command | Measures | Output |
|---|---|---|
| `python tasks.py eval` | Full pipeline with the procedural generator | `results/eval_procedural.json` |
| `python tasks.py eval-diffusion-feasible` | Filtered diffusion model, default loop budget | `results/feasible/` |
| `python tasks.py eval-diffusion-budget` | Filtered diffusion model, 8 × 5 loop budget | `results/feasible_budget/` |
| `python tasks.py eval-parser` | Rule parser vs base SLM vs fine-tuned SLM | `results/parser_comparison.*` |

Experiment IDs in the output: **E1** vectorizer IoU · **E2** rule-engine mutation testing · **E3** flag rate on dataset plans · **E4** closed loop · **E5** parser · **E6** exports · **E7** multi-storey homes.

## Configuration

All thresholds and settings live in YAML files under `configs/`:

| File | Purpose |
|---|---|
| `default.yaml` | Procedural generator, rule thresholds (span 5 m, room sizes and more), parser backend |
| `diffusion.yaml` | Diffusion generator with the first ControlNet |
| `diffusion_feasible.yaml` | ControlNet fine-tuned on rule-compliant plans |
| `diffusion_feasible_budget.yaml` | Same model, larger loop (8 candidates × 5 cycles); the best setting |

To switch the parser, set `parser.backend` to `rules`, `slm`, `openai` (for example a local 7B model through Ollama) or `hf`.

## Project structure

```
floorplan-assistant/
├── fpa/                     core package
│   ├── parser/              rule parser, SLM backend, LLM backends, brief generator
│   ├── generator/           layout prior, procedural B0, SD/LoRA/ControlNet training + sampler
│   ├── geometry/            vectorizer and rule engine
│   ├── preprocessing/       ResPlan loader, scale calibration, rasterizer
│   ├── threed/              3D extrusion and voxel detailing
│   ├── export/              DXF, OBJ/GLB and IFC4 writers + validity checks
│   ├── api/                 FastAPI app, job runner, SQLite storage
│   ├── loop.py              closed generation–validation loop
│   └── building.py          multi-storey homes and edit re-checks
├── ui/                      web UI (three.js, works offline)
├── scripts/                 data, training, evaluation and diagnosis scripts
├── configs/                 YAML configurations
├── tests/                   unit and contract tests, hand-written briefs
├── documentation/           results, issue log, screenshots
├── results/                 evaluation outputs (JSON)
└── tasks.py                 cross-platform task runner
```

## Troubleshooting (Windows)

| Problem | Fix |
|---|---|
| `pip.exe` is blocked by Application Control | Use `python -m pip ...` instead of `pip ...` |
| Working offline (for example on mobile data) | Set `$env:HF_HUB_OFFLINE = "1"` once the models are downloaded |
| GPU memory spills into shared memory and training slows down | Train the ControlNet at `--resolution 384`, and close other GPU programs |
| `Activate.ps1` is blocked | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| A long training run was interrupted | Re-run the same command with `--resume` |

## Limitations and roadmap

**Current limitations**

- With the diffusion model, the room count matches the brief on only **8%** of validated plans. The plans are structurally valid but often have a different number of rooms.
- Multi-storey homes work with the procedural generator (98%) but **not yet with the diffusion model**, because ResPlan has very few stair plans.
- The rule engine checks necessary conditions, not sufficient ones. It is an early-design assistant, not a structural certification.

**Roadmap**

- [ ] Longer diffusion training on a larger GPU
- [ ] Synthetic rule-compliant training plans
- [ ] Stronger room-count conditioning and more stair data for multi-storey diffusion
- [ ] SLM synonym augmentation, and a comparison with a 7B LLM through Ollama
- [x] Fine-tuning on rule-compliant plans (0% → 80% validated)
- [x] Fine-tuned SLM parser (16.5% → 59.5% on unseen phrasing)
- [x] Multi-storey homes and plan editing

## Licence and credits

- **Data:** [ResPlan](https://github.com/m-agour/ResPlan) by Abouagour & Garyfallidis ([arXiv:2508.14006](https://arxiv.org/abs/2508.14006), 2025), CC BY 4.0. The authors do not endorse this project.
- **Models:** [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (CreativeML OpenRAIL-M) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0).
- **Viewer:** [three.js](https://threejs.org/) (MIT).
- Deviations from the original project report are documented in [`documentation/issue_log.md`](documentation/issue_log.md).

> ⚠️ **Disclaimer:** this tool supports early design exploration. Final designs must be reviewed by a licensed architect or engineer against the local building code.

---

<div align="center">
Made by <b>Omar Bourkab</b> · AIN 4312 · Bahçeşehir University
</div>
