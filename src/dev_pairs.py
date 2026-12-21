#!/usr/bin/env python3
"""Source C versions of the development emails (partitions dev_fit and dev_threshold).

Only a few development A/C pairs exist from the first pilot base (dev_c_base). The development partitions hold
many more Source A emails; this script rewrites those (same rewriter, prompt and settings as Source C), applies
the same rules (v3 and v4) and adds the passing rewrites as Source C rows paired to their A email. The rewrite
of an email keeps it in the same partition and cluster as its original. Rewrites that fail the rules are
dropped (the A email stays as an unpaired development email). Development data only.

  python src/dev_pairs.py prepare [--from-train N]   # master list (stable ids), new + retry files
  python src/extend_source_c.py rewrite --file <dev_rewrite_new.csv>               # GPU, greedy (as Source C)
  python src/extend_source_c.py rewrite --file <dev_rewrite_retry.csv> --sample 1  # GPU, sampled retries (dev only)
  python src/dev_pairs.py finish       # first passing candidate per email -> partitions dev_fit / dev_threshold
--from-train N moves whole clusters of N Source A emails per class from the training partition into the two
development partitions (alternating) so that more of them can be rewritten. Development data only.
Needs PHISHING_ROOT and make_partitions.py output.
"""
import glob
import os
import re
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


NEW = os.path.join(CLEAN, "dev_rewrite_new.csv")
RETRY = os.path.join(CLEAN, "dev_rewrite_retry.csv")
COLS = ["base_id", "id", "partition", "y", "text", "cluster"]


def from_train(master, n_per_class):
    """Move whole training clusters (Source A emails) into the development partitions; returns new master rows."""
    tr = pd.read_csv(os.path.join(PART, "train.csv"))
    d = load()
    taken = set(master.id.astype(str))
    rng = __import__("random").Random(42)
    moved = []
    for y in (0, 1):
        a = tr[(tr.source == "A") & (tr.y == y) & ~tr.id.astype(str).isin(taken)]
        cl = sorted(a.cluster.unique())
        rng.shuffle(cl)
        got, k = 0, 0
        for c in cl:
            if got >= n_per_class:
                break
            part = PARTS[k % 2]
            k += 1
            moved.append((c, part))
            got += int(((a.cluster == c)).sum())
    mv = pd.DataFrame(moved, columns=["cluster", "to"])
    rows = tr[tr.cluster.isin(mv.cluster)].merge(mv, on="cluster")
    tr2 = tr[~tr.cluster.isin(mv.cluster)]
    for part in PARTS:
        add = rows[rows.to == part].drop(columns="to").assign(partition=part)
        d[part] = pd.concat([d[part], add[d[part].columns]], ignore_index=True)
        d[part].to_csv(os.path.join(PART, f"{part}.csv"), index=False)
    tr2.to_csv(os.path.join(PART, "train.csv"), index=False)
    a = rows[rows.source == "A"].copy()
    a["partition"] = a.to
    a["base_id"] = range(int(master.base_id.max()) + 1, int(master.base_id.max()) + 1 + len(a))
    print(f"moved {len(rows)} training emails ({len(a)} Source A) in {len(mv)} clusters to development; "
          f"A moved by class {a.groupby('y').size().to_dict()}; train now {tr2.groupby(['source', 'y']).size().to_dict()}")
    return a[COLS]


def done_ids(files):
    ids = set()
    for f in files:
        if os.path.exists(f):
            ids |= set(pd.read_csv(f).base_id)
    return ids


def prepare():
    d = load()
    if os.path.exists(INPUT):
        master = pd.read_csv(INPUT)                                   # keep ids stable across runs
    else:
        rows = []
        for n, x in d.items():
            has_c = set(x[x.source == "C"].pair)
            rows.append(x[(x.source == "A") & ~x.pair.isin(has_c)].assign(partition=n))
        master = pd.concat(rows, ignore_index=True)
        master["base_id"] = range(900000, 900000 + len(master))       # ids that cannot clash with the test base_ids
        master = master[COLS]
    if "--from-train" in sys.argv:
        n = int(sys.argv[sys.argv.index("--from-train") + 1])
        master = pd.concat([master, from_train(master, n)], ignore_index=True)
        d = load()
    master.to_csv(INPUT, index=False)
    has_c = set()
    for x in d.values():
        has_c |= set(x[x.source == "C"].pair.astype(str))
    open_ = master[~master.id.astype(str).isin(has_c)]
    greedy = done_ids([REW, os.path.join(OUTD, "rewrites_dev_rewrite_new.csv")])
    new = open_[~open_.base_id.isin(greedy)]
    retry = open_[open_.base_id.isin(greedy)]
    new.to_csv(NEW, index=False)
    retry.to_csv(RETRY, index=False)
    print(f"master {len(master)} development A emails | still without a C partner: {len(open_)} "
          f"(never rewritten: {len(new)} {new.groupby('y').size().to_dict()}; "
          f"rewritten but failing, for sampled retries: {len(retry)} {retry.groupby('y').size().to_dict()})")


def candidate_files():
    f = [REW, os.path.join(OUTD, "rewrites_dev_rewrite_new.csv")]
    for pat in ("rewrites_dev_rewrite_retry_s*.csv",):
        f += sorted(glob.glob(os.path.join(OUTD, pat)), key=lambda q: int(re.search(r"_s(\d+)", q).group(1)))
    return [x for x in f if os.path.exists(x)]


def finish():
    files = candidate_files()
    if not files:
        sys.exit("no rewrite files found. Run the rewrite first.")
    inp = pd.read_csv(INPUT)
    cand = {}
    for f in files:
        r = pd.read_csv(f).drop_duplicates("base_id", keep="last")
        for b, raw in zip(r.base_id, r.raw):
            cand.setdefault(int(b), []).append((os.path.basename(f), raw))
    new, reasons, where, tried = [], {}, {}, 0
    for _, r in inp.iterrows():
        for fname, raw in cand.get(int(r["base_id"]), []):
            tried += 1
            t, _rm = E.tidy(raw, r["text"])
            flags, _n = E.check(r["text"], t)
            if flags:
                for fl in flags:
                    reasons[fl] = reasons.get(fl, 0) + 1
                continue
            new.append(dict(partition=r["partition"], source="C", id="pC" + str(r["id"]), y=int(r["y"]), text=t,
                            cluster=int(r["cluster"]), pair=r["id"]))
            where[fname] = where.get(fname, 0) + 1
            break
    new = pd.DataFrame(new)
    d = load()
    for n, x in d.items():
        x = x[~x.id.astype(str).str.startswith("pC")]               # idempotent: drop rows from an earlier finish
        add = new[new.partition == n] if len(new) else new
        x = pd.concat([x, add[x.columns.intersection(add.columns)]], ignore_index=True) if len(add) else x
        x.to_csv(os.path.join(PART, f"{n}.csv"), index=False)
        c = x[x.source == "C"]
        print(f"{n}: {len(x)} emails | C rows {c.groupby('y').size().to_dict()} | A {x[x.source == 'A'].groupby('y').size().to_dict()}")
    tot = new.groupby("y").size().to_dict() if len(new) else {}
    print(f"development pairs by class (target 300 or more): {tot}")
    print(f"emails {len(inp)} | candidates tried {tried} | passing {len(new)} | passed in file: {where} | rejected reasons: {reasons}")
    E.log(f"development pairs | {len(inp)} emails | {len(new)} pairs | by file {where} | {reasons}")


if __name__ == "__main__":
    {"prepare": prepare, "finish": finish}[sys.argv[1] if len(sys.argv) > 1 else "prepare"]()
