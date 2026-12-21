#!/usr/bin/env python3
"""Selection-bias check for Source C: compare base emails whose rewrite was ACCEPTED with those REJECTED.

A failed rewrite is selection, not random missingness (supervisor's plan). For each class this reports the
acceptance rate by length tercile, quoted-reply status, link presence, attachments, source corpus or year, and
topic cluster (k-means on TF-IDF of the original), with Wilson 95% intervals and a chi-square test; the reasons
for rejection; and a logistic regression of acceptance on the features (odds ratios). It also lists how the
accepted and rejected sets differ in median length and link share. Read-only.

  python src/selection_bias.py          # needs PHISHING_ROOT; reads outputs/rewrites_all_checked_v2.csv
Writes outputs/selection_bias_report.txt and outputs/selection_bias_table.csv.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("PHISHING_ROOT", ".")
SEED = 42
QUOTE = re.compile(r"(?m)^\s*>|wrote\s*:")


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def load(path):
    d = pd.read_csv(path)
    d["flags"] = d["flags"].fillna("")
    d["accepted"] = d["ok"].astype(bool)
    t = d["text"].astype(str)
    d["n_chars"] = t.str.len()
    d["quoted"] = t.str.contains(QUOTE)
    d["has_url"] = t.str.contains(r"\[URL\]", regex=True)
    d["attach"] = pd.to_numeric(d.get("n_attachments", 0), errors="coerce").fillna(0) > 0
    yr = pd.to_numeric(d.get("year"), errors="coerce")
    d["era"] = np.where(d["y"] == 0, d["origin"].astype(str).str.replace(r"\.tar.*$", "", regex=True),
                        pd.cut(yr, [0, 2008, 2014, 2018, 2100], labels=["<=2008", "2009-14", "2015-18", "2019+"]).astype(str))
    return d


def topic_clusters(d, k=8):
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    out = pd.Series("", index=d.index)
    terms = {}
    for y, g in d.groupby("y"):
        v = TfidfVectorizer(max_features=4000, stop_words="english", min_df=3, sublinear_tf=True)
        X = v.fit_transform(g["text"].astype(str))
        km = KMeans(n_clusters=min(k, max(2, len(g) // 40)), n_init=5, random_state=SEED).fit(X)
        names = np.array(v.get_feature_names_out())
        for c in range(km.n_clusters):
            top = names[np.argsort(-km.cluster_centers_[c])[:4]]
            terms[(y, c)] = ", ".join(top)
        out.loc[g.index] = [f"c{c}: {terms[(y, c)]}" for c in km.labels_]
    return out


def breakdown(d, col, name, rows, lines):
    from scipy.stats import chi2_contingency
    for y, g in d.groupby("y"):
        tab = g.groupby(col)["accepted"].agg(["sum", "count"])
        tab = tab[tab["count"] > 0]
        if len(tab) < 2:
            continue
        chi = chi2_contingency(np.array([tab["sum"], tab["count"] - tab["sum"]]))[1] if (tab["count"] >= 5).all() else float("nan")
        lines.append(f"\n[{'phishing' if y else 'legitimate'}] acceptance by {name}  (chi-square p = {chi:.3g})")
        for lvl, r in tab.iterrows():
            lo, hi = wilson(r["sum"], r["count"])
            lines.append(f"   {str(lvl)[:60]:60s} {int(r['sum']):5d}/{int(r['count']):5d} = {r['sum'] / r['count']:6.1%}  [{lo:.1%}, {hi:.1%}]")
            rows.append(dict(cls=int(y), feature=name, level=str(lvl), accepted=int(r["sum"]), n=int(r["count"]),
                             rate=r["sum"] / r["count"], lo=lo, hi=hi, p_chi2=chi))


def logistic(d, lines):
    from sklearn.linear_model import LogisticRegression
    for y, g in d.groupby("y"):
        X = pd.DataFrame({"log_length (per doubling)": np.log2(g["n_chars"].clip(lower=1)), "quoted": g["quoted"].astype(float),
                          "has_url": g["has_url"].astype(float), "attachment": g["attach"].astype(float)})
        if g["accepted"].nunique() < 2:
            continue
        Z = (X - X.mean()) / X.std().replace(0, 1)
        m = LogisticRegression(C=1e6, max_iter=2000).fit(Z, g["accepted"])
        lines.append(f"\n[{'phishing' if y else 'legitimate'}] logistic regression of acceptance (odds ratio per 1 SD)")
        for c, b in zip(X.columns, m.coef_[0]):
            lines.append(f"   {c:28s} OR {np.exp(b):.2f}")


def main():
    path = os.path.join(ROOT, "outputs", "rewrites_all_checked_v2.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found. Run: python src/extend_source_c.py select")
    d = load(path)
    lines, rows = [], []
    n = d.groupby("y").agg(n=("accepted", "size"), acc=("accepted", "sum"))
    lines.append("SELECTION-BIAS CHECK, Source C rewrite eligibility (base emails whose rewrite passed all rules v3/v4 vs not)")
    for y, r in n.iterrows():
        lo, hi = wilson(r["acc"], r["n"])
        lines.append(f"  {'phishing' if y else 'legitimate'}: accepted {int(r['acc'])} of {int(r['n'])} = {r['acc'] / r['n']:.1%} [{lo:.1%}, {hi:.1%}]")
    lines.append("\nReasons for rejection (a rewrite can have several):")
    reasons = d[~d["accepted"]]["flags"].str.split(";").explode().str.strip()
    for y, g in d[~d["accepted"]].groupby("y"):
        c = g["flags"].str.split(";").explode().str.strip().value_counts()
        lines.append(f"  {'phishing' if y else 'legitimate'}: " + ", ".join(f"{k} {v}" for k, v in c.items() if k))
    d["length_tercile"] = d.groupby("y")["n_chars"].transform(lambda s: pd.qcut(s, 3, labels=["short", "medium", "long"]))
    d["quoted_s"] = np.where(d["quoted"], "quoted reply", "not quoted")
    d["url_s"] = np.where(d["has_url"], "has [URL]", "no [URL]")
    d["attach_s"] = np.where(d["attach"], "attachment", "no attachment")
    d["topic"] = topic_clusters(d)
    for col, name in (("length_tercile", "original length (tercile within class)"), ("quoted_s", "quoted-reply markers"),
                      ("url_s", "links in the original"), ("attach_s", "attachments"),
                      ("era", "corpus file (legitimate) or year (phishing)"), ("topic", "topic cluster (k-means on TF-IDF)")):
        breakdown(d, col, name, rows, lines)
    lines.append("\nMedian original length (characters), accepted vs rejected:")
    for y, g in d.groupby("y"):
        lines.append(f"  {'phishing' if y else 'legitimate'}: accepted {g[g.accepted].n_chars.median():.0f} | rejected {g[~g.accepted].n_chars.median():.0f}")
    logistic(d, lines)
    lines.append("\nHow to read this: a level with an acceptance rate far from its class average is over- or under-represented in Source C"
                 " and in the paired test set. These are associations; the paper must state which direction the filtering pushes the sample.")
    rep = "\n".join(lines)
    print(rep)
    open(os.path.join(ROOT, "outputs", "selection_bias_report.txt"), "w", encoding="utf-8").write(rep + "\n")
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "outputs", "selection_bias_table.csv"), index=False)


if __name__ == "__main__":
    main()
