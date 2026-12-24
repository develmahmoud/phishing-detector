#!/usr/bin/env python3
"""Source B against Source A: DESCRIPTIVE only (protocol section 8: B differs from A in corpus, topic and how it was written,
so a difference cannot be put down to writing style or AI authorship alone).

  python src/source_b_analysis.py [--models qwen35_27b,gemma4_31b,mistral_small_32] [--n-boot 10000]

Reads outputs/test_<model>.csv (sources A and B) and data_clean/partitions/test_clusters.csv. No email text is read.
For every model and prompt: FPR (legitimate) and FNR (phishing) of B with Wilson intervals; B minus A; and the prompt
effect Delta = rate(P3) - rate(P1) in A and in B and their difference. A and B are different emails, so their clusters
are resampled independently (10,000 draws, seed 42). Unparseable answers count as errors. Intervals are not corrected
for multiple comparisons. Output: outputs/analysis/source_b_report.txt and source_b_cells.csv.
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("PHISHING_ROOT", ".")
PIDS = [f"P{i}" for i in range(1, 7)]
SEED = 42


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(models):
    cl = pd.read_csv(os.path.join(ROOT, "data_clean", "partitions", "test_clusters.csv"))
    cl = cl[cl.source.isin(["A", "B"])].set_index("id").cluster
    parts = []
    for m in models:
        d = pd.read_csv(os.path.join(ROOT, "outputs", f"test_{m}.csv"), usecols=["source", "id", "y", "prompt_id", "pred"])
        d = d[d.source.isin(["A", "B"])].copy()
        d["error"] = (pd.to_numeric(d.pred, errors="coerce") != d.y).astype(int)
        d["model"] = m
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    if d.duplicated(["model", "id", "prompt_id"]).any():
        sys.exit("repeated rows in the result files")
    e = d.pivot(index="id", columns=["model", "prompt_id"], values="error")
    if e.isna().any().any():
        sys.exit("Some emails are missing a model or prompt. Is phase 2 complete for every model?")
    y = d.groupby("id").y.first()
    miss = e.index.difference(cl.index)
    if len(miss):
        sys.exit(f"{len(miss)} test emails have no cluster id")
    return e.astype(float), y, cl.reindex(e.index)


def draws(E, cl, n_boot, rng):
    g = E.groupby(cl.loc[E.index].values)
    s, n = g.sum().to_numpy(), g.size().to_numpy(float)
    k, out, left = len(n), [], n_boot
    while left:
        b = min(left, 500)
        w = rng.multinomial(k, np.full(k, 1 / k), size=b).astype(float)
        out.append((w @ s) / (w @ n)[:, None])
        left -= b
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="qwen35_27b,gemma4_31b,mistral_small_32")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    models = a.models.split(",")
    e, y, cl = load(models)
    out = os.path.join(ROOT, "outputs", "analysis")
    os.makedirs(out, exist_ok=True)
    cols = list(e.columns)
    ix = {c: i for i, c in enumerate(cols)}
    L, rows = [], []
    ci = lambda v: np.percentile(v, [2.5, 97.5], axis=0)
    fmt = lambda est, lo, hi: f"{100 * est:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"
    for yv, metric in ((0, "FPR"), (1, "FNR")):
        idA = [i for i in e.index if i.startswith("A") and y[i] == yv]
        idB = [i for i in e.index if i.startswith("B") and y[i] == yv]
        EA, EB = e.loc[idA], e.loc[idB]
        L.append(f"\n===== {metric}: {len(idA)} emails in A, {len(idB)} in B; clusters {cl[idA].nunique()} and {cl[idB].nunique()} =====")
        bA = draws(EA, cl, a.n_boot, np.random.default_rng(SEED))
        bB = draws(EB, cl, a.n_boot, np.random.default_rng(SEED + 1))
        rA, rB = EA.mean().to_numpy(), EB.mean().to_numpy()
        lo, hi = ci(bB - bA)
        cellB = {}
        for m in models:
            for p in PIDS:
                j = ix[(m, p)]
                k = int(EB[(m, p)].sum())
                w = wilson(k, len(EB))
                cellB[(m, p)] = f"{100 * rB[j]:.1f} ({100 * w[0]:.1f}-{100 * w[1]:.1f})"
                rows.append(dict(metric=metric, model=m, prompt=p, rate_A=rA[j], rate_B=rB[j], B_minus_A=rB[j] - rA[j],
                                 lo=lo[j], hi=hi[j]))
        L.append(f"{metric} of B in %, Wilson 95% CI")
        L.append(pd.DataFrame({p: {m: cellB[(m, p)] for m in models} for p in PIDS}).to_string())
        L.append(f"{metric} B minus A in points, independent cluster bootstrap 95% CI (descriptive; not corrected for multiple comparisons)")
        L.append(pd.DataFrame({p: {m: fmt(rB[ix[(m, p)]] - rA[ix[(m, p)]], lo[ix[(m, p)]], hi[ix[(m, p)]]) for m in models}
                               for p in PIDS}).to_string())
        if yv == 0:
            L.append("\nPROMPT EFFECT Delta = FPR(P3) - FPR(P1) (negative: P3 gives fewer false alarms)")
            for m in models:
                i1, i3 = ix[(m, "P1")], ix[(m, "P3")]
                dA, dB = bA[:, i3] - bA[:, i1], bB[:, i3] - bB[:, i1]
                pA, pB = rA[i3] - rA[i1], rB[i3] - rB[i1]
                l1, h1 = ci(dA)
                l2, h2 = ci(dB)
                l3, h3 = ci(dB - dA)
                L.append(f"  {m:18s} A {fmt(pA, l1, h1)} | B {fmt(pB, l2, h2)} | B minus A {fmt(pB - pA, l3, h3)}")
    L.append("\nDescriptive comparison: B differs from A in corpus, topic and how the text was produced; do not read a gap as a writing-style effect.")
    text = "\n".join(L)
    pd.DataFrame(rows).to_csv(os.path.join(out, "source_b_cells.csv"), index=False)
    with open(os.path.join(out, "source_b_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nfiles written to {out}")


if __name__ == "__main__":
    main()
