#!/usr/bin/env python3
"""Build the development pilot set: about 100 emails per source (A, B, C), both classes.

A and C are paired: they come from the development base drawn with `extend_source_c.py draw --dev` and
rewritten with `rewrite --dev`. Only rewrites that pass rules v3 are used, and the original is the A email.
B comes from a leftover pool of Source B (not the test set). Nothing here touches the test files.

  python src/make_pilot_set.py --b-pool data_clean/pilot_B.csv --n-per-class 50

Needs PHISHING_ROOT. Output: data_clean/pilot_set.csv with columns source,id,y,text.
Limitation: near-duplicate and cluster checks are not done here; exact text overlap with the test files is removed.
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extend_source_c as E  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
OUTD = os.path.join(ROOT, "outputs")


def test_texts():
    seen = set()
    for f in ["source_A_final.csv", "source_A_final_v2.csv", "source_C_final.csv", "source_C_final_v2.csv", "source_B.csv"]:
        p = os.path.join(CLEAN, f)
        if os.path.exists(p):
            seen |= set(pd.read_csv(p).text.astype(str).str.strip())
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b-pool", required=True, help="CSV of leftover Source B emails with columns text,y")
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    base = pd.read_csv(os.path.join(CLEAN, E.DEV_BASE))
    rew = pd.read_csv(os.path.join(OUTD, E.DEV_REWRITES))
    base["base_id"] = base.base_id.astype(int)
    rew["base_id"] = rew.base_id.astype(int)
    C = base.merge(rew[["base_id", "raw"]], on="base_id")
    t = [E.tidy(r, o) for r, o in zip(C.raw, C.text)]
    C["text_c"] = [x for x, _ in t]
    C["ok"] = [len(E.check(o, x)[0]) == 0 for o, x in zip(C.text, C.text_c)]
    C = C[C.ok]
    excl = test_texts()
    C = C[~C.text.str.strip().isin(excl)]
    print("dev pairs passing the checks:", C.groupby("y").size().to_dict())

    parts = []
    for y in (0, 1):
        c = C[C.y == y].sample(frac=1, random_state=a.seed).head(a.n_per_class)
        if len(c) < a.n_per_class:
            print(f"WARNING: only {len(c)} dev pairs for class {y}; draw more with `draw --dev`")
        parts.append(pd.DataFrame({"source": "A", "id": "A" + c.base_id.astype(str), "y": y, "text": c.text}))
        parts.append(pd.DataFrame({"source": "C", "id": "C" + c.base_id.astype(str), "y": y, "text": c.text_c}))

    B = pd.read_csv(a.b_pool)
    if not {"text", "y"} <= set(B.columns):
        sys.exit(f"{a.b_pool} needs columns text and y; it has {list(B.columns)}")
    B = B[~B.text.astype(str).str.strip().isin(excl)].reset_index(drop=True)
    for y in (0, 1):
        b = B[B.y == y].sample(n=min(a.n_per_class, int((B.y == y).sum())), random_state=a.seed)
        if len(b) < a.n_per_class:
            print(f"WARNING: only {len(b)} Source B emails for class {y}")
        parts.append(pd.DataFrame({"source": "B", "id": "B" + b.index.astype(str), "y": y, "text": b.text}))

    out = pd.concat(parts, ignore_index=True)
    out["text"] = out.text.astype(str)
    assert out.id.is_unique, "ids must be unique"
    path = os.path.join(CLEAN, "pilot_set.csv")
    out.to_csv(path, index=False)
    print(out.groupby(["source", "y"]).size().unstack().to_string())
    print("saved", path)
    E.log(f"pilot set built | {len(out)} emails | per class {a.n_per_class} | seed {a.seed} | data_clean/pilot_set.csv")


if __name__ == "__main__":
    main()
