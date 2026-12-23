#!/usr/bin/env python3
"""Cluster-disjoint partitions: test (fixed), development-fit, development-threshold, and training.

Every email in the test files and in the development/training pools is placed in a cluster; an email joins a
cluster when it has (a) the same normalized text, (b) a TF-IDF cosine similarity of at least 0.8 to another
member (word 1-2 grams; a stricter threshold than the 0.9 used for reporting, to catch campaigns and templates),
(c) the same template key (first 20 words with digits masked, at least 15 words), or (d) the same base_id as an
A/C partner. Clusters are the unit of assignment: a cluster never crosses a partition boundary.

  1. Clusters that contain a test email are test clusters. Every other email in them is DROPPED from the
     development and training pools (counted in the report); test emails are never moved.
  2. The other clusters are shuffled (seed 42) and assigned to dev-fit, dev-threshold or training so that each
     source and class gets its development quota first (default 200 per class per source for each of the two
     development partitions, i.e. 400 per class per source; the plan asks for 300 to 500). Clusters that hold
     paired development A/C emails are preferred for development.
  3. Output (data_clean/partitions/): dev_fit.csv, dev_threshold.csv, train.csv, test_clusters.csv (cluster id
     of every test email, for the cluster bootstrap), partition_report.txt. Verified in the script: no cluster in
     two partitions; no normalized text shared across partitions or with the test pool.

  python src/make_partitions.py [--quota 200]     # needs PHISHING_ROOT and scikit-learn
Pools used (missing files are skipped): source_A/B/C/D_final*.csv (test); dev_c_base.csv with outputs/rewrites_dev.csv
(development A/C pairs); the latest baseline_train_after_w*.csv (Source A leftovers); dev_B_pool.csv and
train_B_pool.csv (Source B).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
OUTD = os.path.join(ROOT, "outputs")
PART = os.path.join(CLEAN, "partitions")
SEED = 42
SIM = 0.8
TAG = "v2"  # "v3" = Source C rewritten with Phi-4 (deviations 37-39)
TEST_FILES = {}


def set_tag(tag):
    global TAG, TEST_FILES
    TAG = tag
    TEST_FILES = {"A": f"source_A_final_{tag}.csv", "B": "source_B_final_v2.csv", "C": f"source_C_final_{tag}.csv", "D": "source_D_final.csv"}


set_tag("v2")


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip().lower()


def template_key(t):
    w = re.sub(r"\d+", "0", norm(t)).split()
    return " ".join(w[:20]) if len(w) >= 15 else None


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def load_all():
    rows = []
    for src, f in TEST_FILES.items():
        path = os.path.join(CLEAN, f)
        if os.path.exists(path):
            d = pd.read_csv(path)
            key = d["base_id"].astype(int) if "base_id" in d.columns else pd.Series(range(len(d)))
            rows.append(pd.DataFrame({"role": "test", "source": src, "id": src + key.astype(str), "y": d["y"].astype(int),
                                      "text": d["text"], "pair": key if src in ("A", "C") else -1}))
        else:
            print(f"{f}: not found, skipped")
    dp3 = os.path.join(CLEAN, "dev_pairs_v3.csv")
    if TAG == "v3":
        b = pd.read_csv(dp3)
        for src, col in (("A", "text_a"), ("C", "text_c")):
            rows.append(pd.DataFrame({"role": "pool", "source": src, "id": "d" + src + b.base_id.astype(str), "y": b.y.astype(int),
                                      "text": b[col], "pair": b.base_id.astype(int), "dev_pair": True}))
        print(f"development pairs (Phi-4): {len(b)} {b.groupby('y').size().to_dict()}")
    # development A/C pairs: dev_c_base (A text) with its rewrite from outputs/rewrites_dev.csv if it passes the rules
    dev = os.path.join(CLEAN, "dev_c_base.csv")
    if TAG == "v2" and os.path.exists(dev):
        b = pd.read_csv(dev)
        rows.append(pd.DataFrame({"role": "pool", "source": "A", "id": "dA" + b.base_id.astype(str), "y": b.y.astype(int),
                                  "text": b.text, "pair": b.base_id.astype(int), "dev_pair": True}))
        rp = os.path.join(OUTD, "rewrites_dev.csv")
        if os.path.exists(rp):
            import extend_source_c as E
            r = pd.read_csv(rp).drop_duplicates("base_id", keep="last")
            m = b.merge(r[["base_id", "raw"]], on="base_id")
            keep = []
            for _, x in m.iterrows():
                t, _rm = E.tidy(x["raw"], x["text"])
                flags, _n = E.check(x["text"], t)
                if not flags:
                    keep.append(dict(role="pool", source="C", id="dC" + str(x["base_id"]), y=int(x["y"]), text=t,
                                     pair=int(x["base_id"]), dev_pair=True))
            if keep:
                rows.append(pd.DataFrame(keep))
            print(f"development pairs: {len(b)} dev A emails | {len(m)} with a rewrite | {len(keep)} rewrites pass rules v3/v4")
    waves = sorted(glob.glob(os.path.join(CLEAN, "baseline_train_after_w*.csv")),
                   key=lambda p: int(re.search(r"after_w(\d+)", p).group(1)))
    if TAG == "v3":
        waves = [os.path.join(CLEAN, "source_A_leftover_v3.csv")]
    if waves:
        a = pd.read_csv(waves[-1])
        print("Source A leftover pool:", os.path.basename(waves[-1]), a.groupby("y").size().to_dict())
        rows.append(pd.DataFrame({"role": "pool", "source": "A", "id": "pA" + pd.Series(range(len(a))).astype(str),
                                  "y": a.y.astype(int), "text": a.text, "pair": -1}))
    for f, tag in (("dev_B_pool.csv", "dB"), ("train_B_pool.csv", "tB")):
        path = os.path.join(CLEAN, f)
        if os.path.exists(path):
            b = pd.read_csv(path)
            rows.append(pd.DataFrame({"role": "pool", "source": "B", "id": tag + pd.Series(range(len(b))).astype(str),
                                      "y": b.y.astype(int), "text": b.text, "pair": -1, "dev_pair": f.startswith("dev")}))
        else:
            print(f"{f}: not found, skipped")
    d = pd.concat(rows, ignore_index=True)
    d["dev_pair"] = d.get("dev_pair", False)
    d["dev_pair"] = d["dev_pair"].fillna(False).astype(bool)
    return d


def cluster(d):
    from sklearn.feature_extraction.text import TfidfVectorizer
    n = len(d)
    uf = UF(n)
    nt = d.text.map(norm)
    for key in (nt, d.text.map(template_key)):
        first = {}
        for i, k in enumerate(key):
            if k is None or k != k:
                continue
            if k in first:
                uf.union(first[k], i)
            else:
                first[k] = i
    pair_first = {}
    for i, (src, p) in enumerate(zip(d.source, d.pair)):
        if p >= 0 and src in ("A", "C"):
            k = (d.role.iloc[i] == "test", int(p))
            if k in pair_first:
                uf.union(pair_first[k], i)
            else:
                pair_first[k] = i
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(nt)
    nedges = 0
    for s in range(0, n, 1000):
        S = (X[s:s + 1000] @ X.T).tocoo()
        m = (S.data >= SIM) & ((S.row + s) < S.col)
        for i, j in zip(S.row[m] + s, S.col[m]):
            uf.union(int(i), int(j))
            nedges += 1
    d["cluster"] = [uf.find(i) for i in range(n)]
    print(f"clustering: {n} emails -> {d.cluster.nunique()} clusters ({nedges} near-duplicate links at cosine >= {SIM})")
    return d


def assign(d, quota, rep):
    rng = np.random.default_rng(SEED)
    test_cl = set(d[d.role == "test"].cluster)
    pool = d[d.role == "pool"].copy()
    linked = pool.cluster.isin(test_cl)
    rep.append(f"pool emails dropped because their cluster contains a test email: {int(linked.sum())} "
               f"{pool[linked].groupby(['source', 'y']).size().to_dict()}")
    pool = pool[~linked].copy()
    # per cluster: counts per (source, class) and whether it holds a development pair
    cl = pool.groupby("cluster").agg(dev=("dev_pair", "max"), size=("id", "size")).reset_index()
    cl["r"] = rng.random(len(cl))
    cl = cl.sort_values(["dev", "r"], ascending=[False, True])
    counts = pool.groupby(["cluster", "source", "y"]).size()
    need = {(p, s, y): quota for p in ("dev_fit", "dev_threshold") for s in ("A", "B") for y in (0, 1)}
    got = {k: 0 for k in need}
    assign_to = {}
    for c in cl.cluster:
        cc = counts.loc[c]
        best, bd = None, 0.0
        for p in ("dev_fit", "dev_threshold"):
            deficit = sum(max(need[(p, s, y)] - got[(p, s, y)], 0) for (s, y) in cc.index if (p, s, y) in need)
            hit = sum(v for (s, y), v in cc.items() if (p, s, y) in need)
            if hit and deficit > bd:
                best, bd = p, deficit
        if best is None:
            assign_to[c] = "train"
        else:
            assign_to[c] = best
            for (s, y), v in cc.items():
                if (best, s, y) in got:
                    got[(best, s, y)] += v
    pool["partition"] = pool.cluster.map(assign_to)
    short = {k: need[k] - got[k] for k in need if got[k] < need[k]}
    rep.append("development quota per partition, source and class: " + str(quota) +
               (" | SHORT: " + str(short) if short else " | all quotas met"))
    return pool


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quota", type=int, default=200, help="development emails per class per source for EACH development partition")
    ap.add_argument("--tag", default="v2", choices=["v2", "v3"], help="v3 = Source A/C pairs rewritten with Phi-4")
    a = ap.parse_args()
    set_tag(a.tag)
    d = cluster(load_all())
    rep = ["PARTITION REPORT (cluster-disjoint; seed 42)"]
    test = d[d.role == "test"]
    rep.append(f"test emails: {test.groupby(['source', 'y']).size().to_dict()} in {test.cluster.nunique()} clusters; "
               f"largest test cluster {int(test.groupby('cluster').size().max())} emails")
    pool = assign(d, a.quota, rep)
    os.makedirs(PART, exist_ok=True)
    cols = ["partition", "source", "id", "y", "text", "cluster", "pair"]
    for name in ("dev_fit", "dev_threshold", "train"):
        x = pool[pool.partition == name]
        x[cols].to_csv(os.path.join(PART, f"{name}.csv"), index=False)
        rep.append(f"{name}: {len(x)} emails, {x.groupby(['source', 'y']).size().to_dict()}, {x.cluster.nunique()} clusters")
    test[["source", "id", "y", "cluster", "pair"]].to_csv(os.path.join(PART, "test_clusters.csv"), index=False)
    # verification
    parts = {n: pool[pool.partition == n] for n in ("dev_fit", "dev_threshold", "train")}
    parts["test"] = test
    cs = {n: set(x.cluster) for n, x in parts.items()}
    names = list(cs)
    bad = [(p, q, len(cs[p] & cs[q])) for i, p in enumerate(names) for q in names[i + 1:] if cs[p] & cs[q]]
    ts = {n: set(x.text.map(norm)) for n, x in parts.items()}
    bad_t = [(p, q, len(ts[p] & ts[q])) for i, p in enumerate(names) for q in names[i + 1:] if ts[p] & ts[q]]
    rep.append(f"CHECK clusters shared between partitions: {bad if bad else 'none'}")
    rep.append(f"CHECK normalized texts shared between partitions: {bad_t if bad_t else 'none'}")
    dv = pool[pool.partition.str.startswith("dev") & pool.source.isin(["A", "C"])]
    pairs = dv.groupby("pair").source.nunique()
    rep.append(f"development A/C pairs usable for the paired analysis: {int((pairs[pairs.index >= 0] == 2).sum())}")
    text = "\n".join(rep)
    print(text)
    open(os.path.join(PART, "partition_report.txt"), "w", encoding="utf-8").write(text + "\n")
    if bad or bad_t:
        sys.exit("PARTITIONS NOT CLEAN: see the report.")


if __name__ == "__main__":
    main()
