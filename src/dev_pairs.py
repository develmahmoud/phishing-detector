#!/usr/bin/env python3
"""Source C versions of the development emails (partitions dev_fit and dev_threshold).

Only a few development A/C pairs exist from the first pilot base (dev_c_base). The development partitions hold
many more Source A emails; this script rewrites those (same rewriter, prompt and settings as Source C), applies
the same rules (v3 and v4) and adds the passing rewrites as Source C rows paired to their A email. The rewrite
of an email keeps it in the same partition and cluster as its original. Rewrites that fail the rules are
dropped (the A email stays as an unpaired development email). Development data only.

  python src/dev_pairs.py prepare      # writes data_clean/dev_rewrite_input.csv (A emails without a C partner)
  python src/extend_source_c.py rewrite --file E:\\phishing-study\\data_clean\\dev_rewrite_input.csv   # GPU
  python src/dev_pairs.py finish       # adds the passing rewrites to partitions/dev_fit.csv and dev_threshold.csv
Needs PHISHING_ROOT and make_partitions.py output.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extend_source_c as E  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
PART = os.path.join(CLEAN, "partitions")
OUTD = os.path.join(ROOT, "outputs")
INPUT = os.path.join(CLEAN, "dev_rewrite_input.csv")
REW = os.path.join(OUTD, "rewrites_dev_rewrite_input.csv")
PARTS = ("dev_fit", "dev_threshold")


def load():
    return {n: pd.read_csv(os.path.join(PART, f"{n}.csv")) for n in PARTS}


def prepare():
    d = load()
    rows = []
    for n, x in d.items():
        has_c = set(x[x.source == "C"].pair)                        # pair ids that already have a C email
        a = x[(x.source == "A") & ~x.pair.isin(has_c)]
        rows.append(a.assign(partition=n))
    a = pd.concat(rows, ignore_index=True)
    a["base_id"] = range(900000, 900000 + len(a))                   # ids that cannot clash with the test base_ids
    a[["base_id", "id", "partition", "y", "text", "cluster"]].to_csv(INPUT, index=False)
    print(f"{INPUT}: {len(a)} development A emails to rewrite {a.groupby(['partition', 'y']).size().to_dict()}")


def finish():
    if not os.path.exists(REW):
        sys.exit(f"{REW} not found. Run the rewrite first.")
    inp = pd.read_csv(INPUT)
    rew = pd.read_csv(REW).drop_duplicates("base_id", keep="last")
    m = inp.merge(rew[["base_id", "raw"]], on="base_id")
    new, reasons = [], {}
    for _, r in m.iterrows():
        t, _rm = E.tidy(r["raw"], r["text"])
        flags, _n = E.check(r["text"], t)
        if flags:
            for f in flags:
                reasons[f] = reasons.get(f, 0) + 1
            continue
        new.append(dict(partition=r["partition"], source="C", id="pC" + str(r["id"]), y=int(r["y"]), text=t,
                        cluster=int(r["cluster"]), pair=r["id"]))
    new = pd.DataFrame(new)
    d = load()
    for n, x in d.items():
        x = x[~x.id.astype(str).str.startswith("pC")]               # idempotent: drop rows from an earlier finish
        add = new[new.partition == n] if len(new) else new
        x = pd.concat([x, add[x.columns.intersection(add.columns)]], ignore_index=True) if len(add) else x
        x.to_csv(os.path.join(PART, f"{n}.csv"), index=False)
        c = x[x.source == "C"]
        print(f"{n}: {len(x)} emails | C rows {c.groupby('y').size().to_dict()} | A {x[x.source == 'A'].groupby('y').size().to_dict()}")
    print(f"rewrites {len(m)} | passing rules v3/v4: {len(new)} | failing reasons: {reasons}")
    E.log(f"development pairs | {len(m)} rewritten | {len(new)} pass v3/v4 | {reasons}")


if __name__ == "__main__":
    {"prepare": prepare, "finish": finish}[sys.argv[1] if len(sys.argv) > 1 else "prepare"]()
