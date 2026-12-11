"""Brief -> JSON pairs for the small-language-model parser (fpa/parser/briefgen.py).

    python scripts/make_slm_data.py               # data/slm/{train,val,test_in,test_heldout}.jsonl

Targets come from the room programs of real ResPlan plans; train/val/test use
the plans of the matching dataset split (no plan is shared across splits).
test_heldout uses wordings that never appear in training. The hand-written
free-form briefs (tests/data/free_form_briefs*.json) are a third test set.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.parser.briefgen import normalize, target_from_spec, write_brief  # noqa: E402
from fpa.parser.llm import SLM_SYSTEM  # noqa: E402
from fpa.preprocessing.store import iter_plans  # noqa: E402


def records(specs, n, pool, seed):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        spec = specs[i % len(specs)] if i < len(specs) else rng.choice(specs)
        t = target_from_spec(spec, rng)
        b = write_brief(t, rng, pool)
        out.append({"brief": b, "target": t.json(), "gold": normalize(json.loads(t.json())), "pool": pool,
                    "messages": [{"role": "system", "content": SLM_SYSTEM}, {"role": "user", "content": b},
                                 {"role": "assistant", "content": t.json()}]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/plans.jsonl")
    ap.add_argument("--out", default="data/slm")
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=400)
    ap.add_argument("--n_test", type=int, default=400)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = {s: [p["spec"] for p in iter_plans(a.data, split=s)] for s in ("train", "val", "test")}
    for s in specs:
        random.Random(7).shuffle(specs[s])
    sets = {"train": records(specs["train"], a.n_train, "train", 1),
            "val": records(specs["val"], a.n_val, "train", 2),
            "test_in": records(specs["test"], a.n_test, "train", 3),
            "test_heldout": records(specs["test"], a.n_test, "heldout", 4)}
    for name, rows in sets.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        st = sum(1 for r in rows if (r["gold"]["storeys"] or 1) > 1)
        print(f"{name}: {len(rows)} pairs ({st} multi-storey)")
    print("example:", sets["train"][0]["brief"], "->", sets["train"][0]["target"])


if __name__ == "__main__":
    main()
