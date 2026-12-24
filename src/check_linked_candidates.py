#!/usr/bin/env python3
"""Read-only count of unused legitimate emails with links (possible supplementary set, NOT part of the frozen test pool).

In the frozen pool about 1% of legitimate and 93% of phishing emails contain [URL] (limitation in deviation 40).

  python src/check_linked_candidates.py                  # needs PHISHING_ROOT, like the other scripts

Prints counts only: no email text, and no file is written. Overlap is exact after removing links, numbers and
punctuation; near duplicates are not detected. Using any of these emails needs a logged deviation.
"""
import os
import re
import sys

import pandas as pd

ROOT = os.environ.get("PHISHING_ROOT", ".")
B = (sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data_clean")).rstrip("/\\") + "/"
POOLS = ["baseline_train_after_dev.csv", "enron_pool.csv", "source_A_leftover_v3.csv"]
USED = ["partitions/train.csv", "partitions/dev_threshold.csv", "test_run_set.csv", "test_run_set_AC.csv",
        "partitions/dev_fit.csv", "pilot_set.csv"]

def norm(t):
    t = re.sub(r"\[(?:url|email_address|phone_number)\]|https?://\S+|www\.\S+|\S+@\S+", " ", str(t).lower())
    return re.sub(r"[^a-z]+", " ", t).strip()

used = {}
for f in list(USED):
    if not os.path.exists(B + f):
        print(f"WARNING: {f} not found, overlap with it is NOT checked")
        USED.remove(f)
        continue
    used[f] = set(pd.read_csv(B + f)["text"].map(norm)) - {""}

seen, keep = set(), []
print("LEGITIMATE EMAILS WITH LINKS")
for f in POOLS:
    d = pd.read_csv(B + f)
    d = d[(d["y"] == 0) & d["text"].astype(str).str.contains(r"\[URL\]|https?://|www\.", regex=True)].copy()
    d["k"] = d["text"].map(norm)
    print(f"\n{f}: {len(d)}")
    for u in USED:
        print(f"  already in {u}: {d['k'].isin(used[u]).sum()}")
    d = d[(d["k"] != "") & ~d["k"].isin(set().union(*used.values()))].drop_duplicates("k")
    d = d[~d["k"].isin(seen)]
    seen |= set(d["k"])
    d["pool"] = f
    print(f"  new and unique: {len(d)}")
    keep.append(d)

c = pd.concat(keep, ignore_index=True)
c["chars"] = c["text"].str.len()
c["masked"] = c["text"].str.contains("[URL]", regex=False)
c["raw_link"] = c["text"].str.contains(r"https?://|www\.", regex=True)
c["len_300_2500"] = c["chars"].between(300, 2500)
if "origin" not in c:
    c["origin"] = ""
c["origin"] = c["origin"].fillna("")
print("\nUSABLE CANDIDATES BY ORIGIN")
print(c.groupby(["pool", "origin"]).agg(n=("k", "size"), masked=("masked", "sum"), raw_link=("raw_link", "sum"),
      median_chars=("chars", "median"), len_300_2500=("len_300_2500", "sum")).to_string())
if "year" in c:
    print("\nYEARS")
    print(c.groupby(["pool", "year"]).size().to_string())
t = pd.read_csv(B + "test_run_set_AC.csv")
p = t[(t["y"] == 1) & t["text"].str.contains("[URL]", regex=False)]["text"].str.len()
print("\nTest phishing with links, length 10/25/50/75/90%:", p.quantile([.1, .25, .5, .75, .9]).astype(int).tolist())
print("Candidates, length 10/25/50/75/90%:             ", c["chars"].quantile([.1, .25, .5, .75, .9]).astype(int).tolist())
print("\nTOTAL USABLE:", len(c), "| length 300-2500:", int(c["len_300_2500"].sum()))
