"""Parser comparison: rule-based vs small language model (off the shelf and
fine-tuned) vs, optionally, a 7B LLM through Ollama.

    python scripts/eval_parser.py                                   # rules + both SLM variants
    python scripts/eval_parser.py --backends rules,slm_ft --limit 100
    python scripts/eval_parser.py --backends rules,slm_base,slm_ft,openai   # + Ollama (qwen2.5:7b-instruct)

Test sets
- test_in:       synthetic briefs, unseen plans, training wordings
- test_heldout:  synthetic briefs, unseen plans, wordings never seen in training
- free_form:     12 hand-written single-storey briefs (tests/data/free_form_briefs.json)
- free_form_st:  12 hand-written briefs with 1-3 storeys (tests/data/free_form_briefs_storeys.json)

Every output goes through the same default filling (spec_from_dict) and is
scored on bedrooms, bathrooms, balconies, storage, area (+-2 %), entrance,
storeys and open plan. Exact match = all fields right. Writes
results/parser_comparison.json and results/parser_comparison.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.config import load_config  # noqa: E402
from fpa.parser.briefgen import FIELDS, field_ok, normalize, spec_to_raw  # noqa: E402
from fpa.parser.parse import parse, spec_from_dict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_sets(data: Path, limit: int | None):
    sets = {}
    for name in ("test_in", "test_heldout"):
        p = data / f"{name}.jsonl"
        if p.exists():
            rows = [json.loads(line) for line in open(p, encoding="utf-8")][:limit]
            sets[name] = [(r["brief"], r["gold"]) for r in rows]
    for name, fn in (("free_form", "free_form_briefs.json"), ("free_form_st", "free_form_briefs_storeys.json")):
        p = ROOT / "tests" / "data" / fn
        if p.exists():
            items = json.loads(p.read_text(encoding="utf-8"))
            sets[name] = [(it["brief"], normalize({"counts": it["counts"], "area": it.get("area"), "entrance": it.get("entrance"),
                                                   "storeys": it.get("storeys", 1),
                                                   "adjacency_types": [["kitchen", "living"]] if it.get("open_plan") else []}))
                          for it in items]
    return sets


def make_runner(name: str, cfg: dict, a):
    if name == "rules":
        return "rule-based parser", lambda b: spec_to_raw(parse(b, backend="rules"))
    from fpa.parser.llm import llm_extract, make_llm

    if name in ("slm_base", "slm_ft"):
        from fpa.parser.slm import SLMChat

        llm = SLMChat(a.base, a.adapter if name == "slm_ft" else None, device=a.device)
        label = f"{Path(a.base).name} " + ("fine-tuned (LoRA)" if name == "slm_ft" else "off the shelf (few-shot)")
    else:
        llm = make_llm(name, cfg)
        label = {"openai": f"LLM via OpenAI-compatible API ({cfg['parser']['openai']['model']})",
                 "hf": f"LLM 4-bit ({cfg['parser']['hf']['model']})"}.get(name, name)
    return label, lambda b: spec_to_raw(spec_from_dict(llm_extract(llm, b, max_retries=a.retries)[0]))


def score(run, rows):
    n = len(rows)
    ok = {f: 0 for f in FIELDS}
    em = valid = 0
    lat = []
    fails = []
    for brief, gold in rows:
        t0 = time.time()
        try:
            pred = normalize(run(brief))
            valid += 1
        except Exception as e:  # invalid output after retries = every field wrong
            pred = {}
            fails.append({"brief": brief, "error": f"{type(e).__name__}: {str(e)[:120]}"})
        lat.append(time.time() - t0)
        r = [field_ok(f, pred, gold) if pred else False for f in FIELDS]
        em += all(r)
        for f, x in zip(FIELDS, r):
            ok[f] += x
        if pred and not all(r) and len(fails) < 8:
            fails.append({"brief": brief, "wrong": {f: [pred.get(f), gold.get(f)] for f, x in zip(FIELDS, r) if not x}})
    return {"n": n, "exact_match": round(em / n, 4), "valid_output": round(valid / n, 4),
            "fields": {f: round(v / n, 4) for f, v in ok.items()},
            "latency_ms_mean": round(1000 * sum(lat) / n, 1), "examples_wrong": fails[:8]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="rules,slm_base,slm_ft")
    ap.add_argument("--base", default=None, help="SLM base model (default: configs parser.slm.base_model)")
    ap.add_argument("--adapter", default=None, help="fine-tuned LoRA (default: configs parser.slm.adapter_dir)")
    ap.add_argument("--data", default="data/slm")
    ap.add_argument("--limit", type=int, default=200, help="briefs per synthetic test set")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    cfg = load_config(a.config)
    sc = cfg["parser"].get("slm", {})
    a.base = a.base or sc.get("base_model", "Qwen/Qwen2.5-0.5B-Instruct")
    a.adapter = a.adapter or sc.get("adapter_dir") or "checkpoints/slm"
    sets = load_sets(Path(a.data), a.limit)
    print({k: len(v) for k, v in sets.items()})
    results = {}
    for b in a.backends.split(","):
        try:
            label, run = make_runner(b.strip(), cfg, a)
        except Exception as e:
            print(f"skip {b}: {type(e).__name__}: {e}")
            results[b] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            continue
        results[b] = {"label": label, "sets": {}}
        for name, rows in sets.items():
            r = score(run, rows)
            results[b]["sets"][name] = r
            print(f"{label:55s} {name:13s} exact {r['exact_match']:.3f} valid {r['valid_output']:.3f} {r['latency_ms_mean']:.0f} ms", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "parser_comparison.json").write_text(json.dumps({"sets": {k: len(v) for k, v in sets.items()}, "results": results}, indent=1), encoding="utf-8")
    names = list(sets)
    md = ["# Parser comparison", "", "Exact match (all of: bedrooms, bathrooms, balconies, storage, area ±2 %, entrance, storeys, open plan).", "",
          "| Parser | " + " | ".join(names) + " | mean latency |", "|---|" + "---|" * (len(names) + 1)]
    for b, r in results.items():
        if "sets" not in r:
            md.append(f"| {b} | " + " | ".join("—" for _ in names) + f" | skipped: {r['error'][:60]} |")
            continue
        lat = sum(r["sets"][n]["latency_ms_mean"] for n in names) / len(names)
        md.append(f"| {r['label']} | " + " | ".join(f"{100 * r['sets'][n]['exact_match']:.1f} %" for n in names) + f" | {lat:.0f} ms |")
    if "test_heldout" in names:
        md += ["", "Per-field accuracy on test_heldout (unseen wordings):", "", "| Parser | " + " | ".join(FIELDS) + " |", "|---|" + "---|" * len(FIELDS)]
        for b, r in results.items():
            if "sets" in r:
                f = r["sets"]["test_heldout"]["fields"]
                md.append(f"| {r['label']} | " + " | ".join(f"{100 * f[x]:.0f}" for x in FIELDS) + " |")
    (out / "parser_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
