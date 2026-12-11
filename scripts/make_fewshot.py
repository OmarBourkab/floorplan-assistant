"""Few-shot examples for the LLM / off-the-shelf SLM parser, drawn from the
TRAINING split only (leakage prevention, Section 4.6), written with the brief
generator of fpa/parser/briefgen.py (training wordings). One example per
storey count, plus one with an en-suite."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.parser.briefgen import target_from_spec, write_brief  # noqa: E402
from fpa.preprocessing.store import iter_plans  # noqa: E402

if __name__ == "__main__":
    rng = random.Random(5)
    out, want = [], [1, 2, 3, 1]
    for p in iter_plans(sys.argv[1] if len(sys.argv) > 1 else "data/processed/plans.jsonl", split="train", limit=400):
        if len(out) == len(want):
            break
        if p["id"] % 7:
            continue
        t = target_from_spec(p["spec"], rng, storeys=want[len(out)])
        t.storeys = want[len(out)]
        if t.area is None or t.entrance is None:
            continue
        out.append({"brief": write_brief(t, rng, "train", noise=False), "output": json.loads(t.json())})
    dst = Path(__file__).resolve().parents[1] / "fpa" / "parser" / "prompts" / "fewshot.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(out)} examples to {dst}")
