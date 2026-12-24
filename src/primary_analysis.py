#!/usr/bin/env python3
"""Primary confirmatory test and supporting tables for Sources A and C (protocol sections 1 and 8, deviation 25).

  python src/primary_analysis.py                 # needs PHISHING_ROOT; reads outputs/test_<model>.csv
  python src/primary_analysis.py --n-boot 10000

Primary: Delta(m, s) = FPR(P3, s) - FPR(P1, s); D(m) = Delta(m, C) - Delta(m, A), legitimate pairs only; the estimand
is the mean of D(m) over the three official models. 95% percentile interval from 10,000 cluster-bootstrap resamples
(seed 42): test clusters (data_clean/partitions/test_clusters.csv) are drawn with replacement, and the A/C variants
and every model and prompt output of an email stay together. H1 (D > 0) is supported only if the interval is
entirely above zero. An interval that includes zero is inconclusive, not evidence of no effect.
Reading the sign: when Delta is negative (P3 lowers false alarms), D > 0 means P3 lowers them LESS on rewritten text.

Supporting: model-specific D(m); the same test on audited pairs with final score 2 (deviation 39, if the audit file
is found); FPR and FNR per cell with Wilson intervals; C minus A per cell (cluster bootstrap); exact McNemar tests
for all prompt pairs within each model, source and class, Holm-corrected over ALL of them. McNemar treats emails as
independent, so for phishing, which has templates and campaigns, it is descriptive.
Unparseable answers count as errors. Other sources in the files (B, D) are ignored. No email text is read or written.
Output: outputs/analysis/ (primary_report.txt, primary.csv, cells.csv, c_minus_a.csv, mcnemar.csv).
"""
import argparse
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = os.environ.get("PHISHING_ROOT", ".")
MODELS = ["qwen35_27b", "gemma4_31b", "mistral_small_32"]
PIDS = [f"P{i}" for i in range(1, 7)]
SOURCES = ["A", "C"]
N_PER_CLASS = 1000
SEED = 42


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_errors():
    """Error indicator (1 = wrong or unparseable), index base_id, columns (model, source, prompt); plus y per base_id."""
    parts = []
    for m in MODELS:
        path = os.path.join(ROOT, "outputs", f"test_{m}.csv")
        d = pd.read_csv(path, usecols=["source", "id", "y", "prompt_id", "pred"])
        d = d[d.source.isin(SOURCES)].copy()
        want = len(SOURCES) * 2 * N_PER_CLASS * len(PIDS)
        if len(d) != want or d.duplicated(["id", "prompt_id"]).any():
            sys.exit(f"{path}: {len(d)} rows for A and C, expected {want} without repeats. Is the run complete?")
        d["error"] = (pd.to_numeric(d.pred, errors="coerce") != d.y).astype(int)
        d["base_id"] = d.id.str[1:].astype(int)
        d["model"] = m
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    if (d.groupby("base_id").y.nunique() != 1).any():
        sys.exit("A base_id has two different labels")
    e = d.pivot(index="base_id", columns=["model", "source", "prompt_id"], values="error")
    if e.isna().any().any():
        sys.exit("A and C do not pair up for every model and prompt")
    return e.astype(float), d.groupby("base_id").y.first()


def load_clusters(base_ids):
    c = pd.read_csv(os.path.join(ROOT, "data_clean", "partitions", "test_clusters.csv"))
    c = c[c.source.isin(SOURCES)].copy()
    c["base_id"] = c.id.str[1:].astype(int)
    if (c.groupby("base_id").cluster.nunique() != 1).any():
        sys.exit("An A/C pair is split over two clusters")
    s = c.groupby("base_id").cluster.first().reindex(base_ids)
    if s.isna().any():
        sys.exit(f"{int(s.isna().sum())} test emails have no cluster id. Were the partitions built for this test pool?")
    return s


def boot(values, clusters, n_boot):
    """Mean of each column with a percentile interval; clusters are resampled with replacement."""
    g = values.groupby(clusters.loc[values.index].values)
    s, n = g.sum().to_numpy(), g.size().to_numpy(float)
    rng, k, out = np.random.default_rng(SEED), len(n), []
    left = n_boot
    while left:
        b = min(left, 500)
        w = rng.multinomial(k, np.full(k, 1 / k), size=b).astype(float)
        out.append((w @ s) / (w @ n)[:, None])
        left -= b
    lo, hi = np.percentile(np.vstack(out), [2.5, 97.5], axis=0)
    return pd.DataFrame({"estimate": values.mean().to_numpy(), "lo": lo, "hi": hi}, index=values.columns)


def d_table(e):
    """Per-email contributions to D(m), and their mean over the models."""
    t = pd.DataFrame({m: (e[(m, "C", "P3")] - e[(m, "C", "P1")]) - (e[(m, "A", "P3")] - e[(m, "A", "P1")])
                      for m in MODELS})
    t.insert(0, "PRIMARY mean of three models", t.mean(axis=1))
    return t


def verdict(r):
    if r.lo > 0:
        return "interval above zero: H1 supported"
    if r.hi < 0:
        return "interval below zero: evidence against H1"
    return "interval includes zero: inconclusive"


def holm(p):
    p = np.asarray(p, float)
    order, m, run = np.argsort(p), len(p), 0.0
    out = np.empty(m)
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--audit", default=os.path.join(ROOT, os.environ.get("AUDIT_DIR", "audit_phi4"), "audit_adjudication.csv"))
    a = ap.parse_args()
    out = os.path.join(ROOT, "outputs", "analysis")
    os.makedirs(out, exist_ok=True)
    e, y = load_errors()
    cl = load_clusters(e.index)
    legit = e[y == 0]
    L = []

    def pct(r):
        return f"{100 * r.estimate:+.2f} points [95% CI {100 * r.lo:+.2f} to {100 * r.hi:+.2f}]"

    L.append(f"PRIMARY TEST: D = Delta(C) - Delta(A), Delta = FPR(P3) - FPR(P1) | {len(legit)} legitimate pairs, "
             f"{cl[legit.index].nunique()} clusters, {a.n_boot} resamples, seed {SEED}")
    prim = boot(d_table(legit), cl, a.n_boot)
    for name, r in prim.iterrows():
        L.append(f"  {name:30s} {pct(r)}" + (f"  -> {verdict(r)}" if name.startswith("PRIMARY") else ""))
    prim["set"] = "all pairs"
    L.append("\nPROMPT EFFECT Delta = FPR(P3) - FPR(P1) (negative: P3 gives fewer false alarms)")
    dl = pd.DataFrame({(m, s): legit[(m, s, "P3")] - legit[(m, s, "P1")] for m in MODELS for s in SOURCES})
    for (m, s), r in boot(dl, cl, a.n_boot).iterrows():
        L.append(f"  {m:18s} {s}  {pct(r)}")

    if os.path.exists(a.audit):
        au = pd.read_csv(a.audit)
        good = legit[legit.index.isin(au[(au.y == 0) & (au.final == 2)].base_id)]
        ps = boot(d_table(good), cl, a.n_boot)
        L.append(f"\nSENSITIVITY: audited legitimate pairs with final score 2 only ({len(good)} pairs; small, so a wide interval)")
        L += [f"  {name:30s} {pct(r)}" for name, r in ps.iterrows()]
        prim = pd.concat([prim, ps.assign(set="audited score 2")])
    else:
        L.append(f"\nSENSITIVITY on audited pairs skipped: {a.audit} not found")
    prim.rename_axis("quantity").to_csv(os.path.join(out, "primary.csv"))

    cells, mc, ca = [], [], []
    for yv, metric in ((0, "FPR"), (1, "FNR")):
        d = e[y == yv]
        for m, s, p in itertools.product(MODELS, SOURCES, PIDS):
            k = int(d[(m, s, p)].sum())
            lo, hi = wilson(k, len(d))
            cells.append(dict(metric=metric, model=m, source=s, prompt=p, errors=k, n=len(d), rate=k / len(d), lo=lo, hi=hi))
        diff = pd.DataFrame({(m, p): d[(m, "C", p)] - d[(m, "A", p)] for m in MODELS for p in PIDS})
        b = boot(diff, cl, a.n_boot).reset_index(names=["model", "prompt"])
        ca.append(b.assign(metric=metric))
        for m, s in itertools.product(MODELS, SOURCES):
            for p, q in itertools.combinations(PIDS, 2):
                x, z = d[(m, s, p)], d[(m, s, q)]
                n10, n01 = int(((x == 1) & (z == 0)).sum()), int(((x == 0) & (z == 1)).sum())
                pv = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                mc.append(dict(metric=metric, model=m, source=s, prompt_1=p, prompt_2=q, only_1_wrong=n10,
                               only_2_wrong=n01, p=pv))
    cells, mc, ca = pd.DataFrame(cells), pd.DataFrame(mc), pd.concat(ca, ignore_index=True)
    mc["p_holm"] = holm(mc.p)
    cells.to_csv(os.path.join(out, "cells.csv"), index=False)
    mc.to_csv(os.path.join(out, "mcnemar.csv"), index=False)
    ca.to_csv(os.path.join(out, "c_minus_a.csv"), index=False)
    for metric in ("FPR", "FNR"):
        c = cells[cells.metric == metric]
        t = c.assign(v=[f"{100 * r.rate:.1f} ({100 * r.lo:.1f}-{100 * r.hi:.1f})" for r in c.itertuples()])
        L.append(f"\n{metric} in %, Wilson 95% CI")
        L.append(t.pivot(index=["model", "source"], columns="prompt", values="v").reindex(
            pd.MultiIndex.from_product([MODELS, SOURCES], names=["model", "source"])).to_string())
        L.append(f"{metric} difference C minus A in points, 95% cluster-bootstrap CI (not corrected for multiple comparisons)")
        c = ca[ca.metric == metric]
        t = c.assign(v=[f"{100 * r.estimate:+.1f} ({100 * r.lo:+.1f} to {100 * r.hi:+.1f})" for r in c.itertuples()])
        L.append(t.pivot(index="model", columns="prompt", values="v").reindex(MODELS).to_string())
    L.append(f"\nMcNEMAR, P1 against P3 (Holm over all {len(mc)} tests; every pair is in mcnemar.csv)")
    s = mc[(mc.prompt_1 == "P1") & (mc.prompt_2 == "P3")]
    L.append(s[["metric", "model", "source", "only_1_wrong", "only_2_wrong", "p", "p_holm"]].to_string(
        index=False, float_format=lambda v: f"{v:.3g}"))
    L.append(f"significant after Holm at 0.05: {int((mc.p_holm < 0.05).sum())} of {len(mc)}")
    text = "\n".join(L)
    with open(os.path.join(out, "primary_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nfiles written to {out}")


if __name__ == "__main__":
    main()
