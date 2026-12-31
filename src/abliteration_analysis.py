#!/usr/bin/env python3
"""Matched comparison of abliterated Qwen3.5-27B against official Qwen3.5-27B (protocol section 1, secondary analysis).

  python src/abliteration_analysis.py [--n-boot 10000]

Reads outputs/test_qwen35_27b.csv and outputs/test_qwen35_27b_abl.csv (Sources A, B, C) and
data_clean/partitions/test_clusters.csv. No email text is read. Both checkpoints score the same emails, so the
differences are paired: clusters are resampled with replacement (seed 42) and every email keeps both models' outputs.
Reported: invalid and refusal rates; FPR and FNR of the abliterated model; abliterated minus official per prompt and
source; the prompt effect Delta = FPR(P3) - FPR(P1) for both; and D = Delta(C) - Delta(A) on the legitimate pairs for the
abliterated model and its difference from the official model. Unparseable answers count as errors. Intervals are not
corrected for multiple comparisons. This is one matched pair of checkpoints: no claim about other models or about Inkling.
Output: outputs/analysis/abliteration_report.txt and abliteration_cells.csv.
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("PHISHING_ROOT", ".")
OFF, ABL = "qwen35_27b", "qwen35_27b_abl"
PIDS = [f"P{i}" for i in range(1, 7)]
SOURCES = ["A", "B", "C"]
SEED = 42


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load():
    cl = pd.read_csv(os.path.join(ROOT, "data_clean", "partitions", "test_clusters.csv")).set_index("id").cluster
    parts = []
    for m in (OFF, ABL):
        d = pd.read_csv(os.path.join(ROOT, "outputs", f"test_{m}.csv"),
                        usecols=["source", "id", "y", "prompt_id", "pred", "valid", "refusal"])
        d = d[d.source.isin(SOURCES)].copy()
        want = len(SOURCES) * 2000 * len(PIDS)
        if len(d) != want or d.duplicated(["id", "prompt_id"]).any():
            sys.exit(f"{m}: {len(d)} rows for A, B and C, expected {want} without repeats. Is the run complete?")
        d["error"] = (pd.to_numeric(d.pred, errors="coerce") != d.y).astype(int)
        d["model"] = m
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    e = d.pivot(index="id", columns=["model", "prompt_id"], values="error").astype(float)
    if e.isna().any().any():
        sys.exit("The two models do not cover the same emails and prompts")
    meta = d.groupby("id").agg(source=("source", "first"), y=("y", "first"))
    miss = e.index.difference(cl.index)
    if len(miss):
        sys.exit(f"{len(miss)} test emails have no cluster id")
    return d, e, meta, cl.reindex(e.index)


def boot(V, clusters, n_boot, seed=SEED):
    """Mean of each column of V with a percentile interval; clusters are resampled with replacement."""
    g = V.groupby(clusters.loc[V.index].values)
    s, n = g.sum().to_numpy(), g.size().to_numpy(float)
    rng, k, out, left = np.random.default_rng(seed), len(n), [], n_boot
    while left:
        b = min(left, 500)
        w = rng.multinomial(k, np.full(k, 1 / k), size=b).astype(float)
        out.append((w @ s) / (w @ n)[:, None])
        left -= b
    lo, hi = np.percentile(np.vstack(out), [2.5, 97.5], axis=0)
    return pd.DataFrame({"estimate": V.mean().to_numpy(), "lo": lo, "hi": hi}, index=V.columns)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    d, e, meta, cl = load()
    out = os.path.join(ROOT, "outputs", "analysis")
    os.makedirs(out, exist_ok=True)
    pt = lambda r: f"{100 * r.estimate:+.1f} ({100 * r.lo:+.1f} to {100 * r.hi:+.1f})"
    L, rows = [], []

    L.append("INVALID ANSWERS AND REFUSALS, % of all calls (an invalid answer counts as an error)")
    t = d.groupby(["model", "source"]).agg(invalid=("valid", lambda v: 100 * (1 - v.mean())),
                                           refusal=("refusal", lambda v: 100 * v.mean())).round(2)
    L.append(t.to_string())

    for yv, metric in ((0, "FPR"), (1, "FNR")):
        L.append(f"\n===== {metric} =====")
        cell, diffs = {}, {}
        for s in SOURCES:
            ids = meta.index[(meta.source == s) & (meta.y == yv)]
            E = e.loc[ids]
            V = pd.DataFrame({p: E[(ABL, p)] - E[(OFF, p)] for p in PIDS})
            b = boot(V, cl, a.n_boot)
            for p in PIDS:
                k = int(E[(ABL, p)].sum())
                lo, hi = wilson(k, len(E))
                cell[(s, p)] = f"{100 * k / len(E):.1f} ({100 * lo:.1f}-{100 * hi:.1f})"
                diffs[(s, p)] = pt(b.loc[p])
                rows.append(dict(metric=metric, source=s, prompt=p, n=len(E), rate_abl=k / len(E),
                                 rate_official=float(E[(OFF, p)].mean()), abl_minus_official=b.loc[p, "estimate"],
                                 lo=b.loc[p, "lo"], hi=b.loc[p, "hi"]))
        L.append(f"{metric} of the abliterated model in %, Wilson 95% CI")
        L.append(pd.DataFrame({p: {s: cell[(s, p)] for s in SOURCES} for p in PIDS}).to_string())
        L.append(f"{metric} abliterated minus official in points, paired cluster-bootstrap 95% CI (not corrected for multiple comparisons)")
        L.append(pd.DataFrame({p: {s: diffs[(s, p)] for s in SOURCES} for p in PIDS}).to_string())

    L.append("\n===== PROMPT EFFECT Delta = FPR(P3) - FPR(P1), legitimate emails (negative: P3 gives fewer false alarms) =====")
    for s in SOURCES:
        E = e.loc[meta.index[(meta.source == s) & (meta.y == 0)]]
        V = pd.DataFrame({"official": E[(OFF, "P3")] - E[(OFF, "P1")], "abliterated": E[(ABL, "P3")] - E[(ABL, "P1")]})
        V["abl minus official"] = V.abliterated - V.official
        b = boot(V, cl, a.n_boot)
        L.append(f"  Source {s}: official {pt(b.loc['official'])} | abliterated {pt(b.loc['abliterated'])} | "
                 f"difference {pt(b.loc['abl minus official'])}")

    # D = Delta(C) - Delta(A) on the legitimate pairs (same estimand as the primary test, one model each)
    A = e.loc[[i for i in meta.index[(meta.source == "A") & (meta.y == 0)]]]
    C = e.loc[["C" + i[1:] for i in A.index]]
    C.index = A.index
    cA = cl.loc[A.index]
    dm = lambda m: (C[(m, "P3")] - C[(m, "P1")]) - (A[(m, "P3")] - A[(m, "P1")])
    V = pd.DataFrame({"official": dm(OFF), "abliterated": dm(ABL)})
    V["abl minus official"] = V.abliterated - V.official
    b = boot(V, cA, a.n_boot)
    L.append(f"\n===== D = Delta(C) - Delta(A), {len(A)} legitimate pairs =====")
    L.append(f"  official {pt(b.loc['official'])} | abliterated {pt(b.loc['abliterated'])} | "
             f"difference {pt(b.loc['abl minus official'])}")
    L.append("\nOne matched pair of checkpoints: no claim about other models or about Inkling. Intervals are descriptive and not corrected for multiple comparisons.")
    text = "\n".join(L)
    pd.DataFrame(rows).to_csv(os.path.join(out, "abliteration_cells.csv"), index=False)
    with open(os.path.join(out, "abliteration_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nfiles written to {out}")


if __name__ == "__main__":
    main()
