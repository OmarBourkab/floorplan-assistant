# Results (Sections 9–11 of the report): procedural generator B0, CPU

Run: `python scripts/run_eval.py --n 300 --generator procedural` on 8 December 2026, on a 2-core CPU with no GPU. Data: ResPlan test split (with the stair class, I-23), the first 300 of 1,575 plans. Raw values are in `results/eval_procedural.json`, seed 42. The confidence intervals are 95% bootstrap intervals over plans or briefs.

Compared with the 2 December run, the test split changed (stair plans added, rendering fix I-22) and the span check bridges openings with the exact wall coordinates (I-21, I-28). E7 (homes with storeys) is new.

These numbers come from the **non-learned procedural generator B0**, run through the full pipeline (parser → B0 → vectorizer → rule engine → loop → 3D → export). They measure the deterministic back end (RQ3) and the closed loop (RQ2) with a simple generator. The diffusion configurations B1–B4 (RQ1, H1, H2, H6) need the GPU training, and `make eval-diffusion` fills them in with the same script.

## Hypotheses that can be tested now

| ID | Criterion (Table 21) | Measured | Verdict |
|---|---|---|---|
| H3 | Validated plan within K = 3 for ≥ 90% of feasible briefs; higher than the first-batch rate | Feasible briefs: **10/10 (100%)**. All 150 briefs: **87.3%** [82.0, 92.0] with the loop vs **24.0%** [17.3, 31.3] with one batch. Homes with 2-3 storeys (51 briefs): **98.0%** [94.1, 100] vs **25.5%** [13.7, 39.2] | Supported for feasible briefs (small n = 10) and for homes with storeys. Over all single-storey briefs, 87.3% is just under 90%. |
| H4 | Mean IoU ≥ 0.85, zero junction gaps; ≥ 95% detection per injected violation | Mean IoU **0.974** [0.967, 0.980]; 88.3% of plans individually ≥ 0.85 (min 0.79). Detection **100%** for every type (n ≈ 167 each). 9 short junction gaps in 300 plans | IoU and detection supported. The zero-gap criterion is not strictly met (9 gaps). |
| H5 | Median ≤ 30 s per batch, ≤ 16 GB; 100% valid DXF/OBJ/IFC | Median **0.22 s** per batch, **0.47 s** per brief (max 1.64 s); **0.63 s** per home with storeys; CPU only; exports **100%** valid (20 single-storey, 10 multi-storey) | Supported for B0. GPU latency is still to be measured with the diffusion model. |

## E1: vectorizer on ground-truth plans (S2.1)

| Metric | Value |
|---|---|
| Mean IoU, room classes | 0.974 [0.967, 0.980] |
| Share of plans with IoU ≥ 0.85 | 88.3% |
| Minimum IoU | 0.791 |
| Short junction gaps (< 0.5 m) | 9 in 300 plans |
| Median time per plan | 48 ms |

## E2: rule-engine mutation testing (S2.2–S2.5)

Violations were injected into valid plans: 37 dataset plans that pass all rules, plus the plans validated by the loop.

| Injected violation | n | Detection rate |
|---|---|---|
| Room shrunk below minimum area | 168 | 100% |
| Bearing walls removed (span > 5 m, expectation computed independently with `maximum_inscribed_circle`) | 167 | 100% |
| Doors of a room deleted (isolated room) | 168 | 100% |
| Wall end cut by 0.6 m (open junction) | 167 | 100% |

## E3: how often unmodified dataset plans are flagged (Section 3.2.6)

This is reported for analysis, not as an error rate. **87.7%** of real ResPlan apartments violate at least one default rule (91.3% before I-21/I-28). By rule: span 81.0%, egress 22.0%, load path 17.7%, room area 4.0%, room width 0.7%.

What this means:

- **Span.** The span limit of 5.0 m (Table 13) is a rule of thumb for timber or joist framing. Real apartments with reinforced-concrete slabs often have open living areas 6–9 m wide. The threshold was fixed in advance and was not tuned. A jurisdiction- or material-specific value belongs in `configs/`.
- **Egress (part of it).** Some of these flags come from the vectorizer, not the plans. Doors are read from the raster by sampling 0.45 m on either side of the opening. In narrow spaces this sometimes picks up the wrong room. This should be quantified on the validation split and is the main improvement target for the vectorizer.

## E4: closed loop vs single batch (150 test briefs, template phrasing)

| | Single batch (B3-like) | Closed loop K = 3 (B4-like) |
|---|---|---|
| Validated | 24.0% [17.3, 31.3] | **87.3%** [82.0, 92.0] |
| Room-count compliance (validated plans) | 100% | 100% |
| Adjacency compliance | 100% | 100% |
| Total area within ±10% | 100% | 100% |
| Median time per brief | 0.23 s | 0.47 s |
| Mean regeneration cycles when validated | 0 | 0.94 |

Every plan forwarded to the 3D module satisfies all rules (S2.7, by construction).

Of the 19 briefs that failed, 14 ended on a span violation; 18 of the 19 are plans of 160–275 m². B0's single double-loaded corridor cannot make deep footprints shallow enough within 3 cycles (the aspect ratio is capped at 4). The other failures were egress (3) and room width (2 briefs; one brief can fail several rules). This is a limitation of the procedural baseline, and the learned generator is expected to be more flexible here.

## E5: parser (rule backend, S1.1)

| Metric | Template briefs (n = 900) | Hand-written free-form briefs (n = 12) |
|---|---|---|
| Schema-valid | 100% | 100% |
| Room counts exact | 99.0% | 100% |
| Entrance side | 100% | 100% |
| Area | 100% within 1% | 100% within 5% |

The free-form set includes one prompt-injection brief (scenario R9), which is handled correctly.

## E6: exports (S2.9)

DXF audit: 0 errors in 20/20 files. OBJ valid: 20/20. IFC4 reopens with IfcOpenShell, with walls, slab and spaces present: 20/20. The median for 3D extrusion plus all exports is 0.09 s.

## E7: homes with 2-3 storeys (new)

51 briefs: 40 synthetic (20 two-storey, 20 three-storey, room programs of test-split plans) and the 11 hand-written briefs with storeys of `tests/data/free_form_briefs_storeys.json`. Each upper floor is generated on top of the validated floor below (`fpa/building.py`).

| | Single batch per floor | Closed loop K = 3 per floor |
|---|---|---|
| Home validated (every floor passes all rules, incl. vertical) | 25.5% [13.7, 39.2] | **98.0%** [94.1, 100] |
| Floors validated | 26.5% | 99.4% |
| Stair cores aligned (minimum IoU with the stair below) | 0.87 | 0.84 (threshold 0.7) |
| Upper-floor bearing walls carried by a wall below | 100% | 100% |
| Room-count compliance / area within ±10% (validated) | 100% / 100% | 100% / 100% |
| Median time per home | 0.21 s | 0.63 s |
| Storeys parsed correctly | — | 100% |
| DXF / OBJ / IFC (3 storeys, stairs) valid | — | 10/10 |

The single-batch rate is low because a home fails as soon as one floor fails, and floors fail independently. The vertical rule never fails for validated homes by construction of the floor-by-floor loop; it catches misaligned stair cores and unsupported walls when a generator ignores the conditioning (as an untrained diffusion model does) and when a plan is edited by hand.

## Parser comparison (rule baseline; SLM rows after training)

`python tasks.py eval-parser` (`results/parser_comparison.md`). Exact match on all of bedrooms, bathrooms, balconies, storage, area ±2 %, entrance, storeys and open plan:

| Parser | Synthetic, training wordings (n = 400) | Synthetic, held-out wordings (n = 400) | Hand-written, 1 storey (n = 12) | Hand-written, storeys (n = 12) |
|---|---|---|---|---|
| Rule-based | 100% | 15.0% | 100% | 83.3% |

The rule parser is exact on the phrasing it was written for and breaks on unseen wording (bedrooms 64%, bathrooms 76%, open plan 47% correct on held-out wordings). The fine-tuned small language model is trained only on the training wordings; the held-out column measures whether it generalises.

## Not yet measured

Measured after GPU training with `make eval-diffusion`:

- H1, H2 and H6 (B1/B2/B3 compliance and transfer)
- FID and candidate diversity
- GPU latency and peak VRAM on the RTX 5070
- E7 with the diffusion generator (upper floors guided by stair core and wall hints)
- The SLM parser rows of the parser comparison (`python tasks.py train-slm`, then `python tasks.py eval-parser`)

Robustness scenarios R2–R8 can reuse `scripts/run_eval.py` with perturbed briefs or plans. R9 is covered by the injection brief and the infeasible-brief handling.
