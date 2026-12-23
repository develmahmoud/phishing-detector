#!/usr/bin/env python3
"""Source C with Phi-4 (deviations 37-39, approved 2026-12-23): build the rewriting input for BOTH classes.

  python src/build_c_phi4.py draw --n-legit 2600 --n-phish-new 1700     # no GPU
Then (GPU, resumable; Phi-4, prompt R3, entity + v6 checks, 2 retry rounds):
  python src/extend_source_c.py rewrite --file E:\\phishing-study\\data_clean\\c_phi4_input.csv --prompt-file src\\prompt_r3.txt --rewriter microsoft/phi-4 --retries 2

Legitimate: Enron pool (enron_pool.csv) minus the 100 trial emails. Phishing: all existing non-development Source C base
phishing emails (their base_id is kept) plus new ones drawn from the leftover Nazario pool (baseline_train_v2.csv), minus
development, pilot and trial emails. Seed 42. Writes data_clean/c_phi4_input.csv (stays off GitHub).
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
OUT = os.path.join(CLEAN, "c_phi4_input.csv")
SEED = 42


def norm(s):
    return s.astype(str).str.strip()


def draw(a):
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists already (drawn before). Delete it only if the professor agrees.")
    excl = set()
    for f in ("enron_trial_input.csv", "phishing_trial_input.csv", "pilot_set.csv", E.DEV_BASE):
        p = os.path.join(CLEAN, f)
        if os.path.exists(p):
            excl |= set(norm(pd.read_csv(p).text))
    print(f"development, pilot and trial emails kept out: {len(excl)}")

    # legitimate (Enron)
    en = pd.read_csv(os.path.join(CLEAN, "enron_pool.csv"))
    en = en[~norm(en.text).isin(excl)]
    if a.n_legit > len(en):
        sys.exit(f"only {len(en)} Enron emails left")
    L = en.sample(n=a.n_legit, random_state=SEED).reset_index(drop=True)
    L["base_id"] = range(1_000_000, 1_000_000 + len(L))
    L["y"], L["origin"], L["n_attachments"], L["source"] = 0, "enron", 0, "A"
    if "year" not in L.columns:
        L["year"] = ""

    # phishing: old base (ids kept) + new draw
    old = E.load_base(include_dev=False)
    old = old[(old.y == 1) & ~norm(old.text).isin(excl)]
    pool = pd.read_csv(os.path.join(CLEAN, "baseline_train_v2.csv"))
    pool = pool[(pool.y == 1) & ~norm(pool.text).isin(excl | set(norm(old.text)))]
    # baseline_train_v2 may still hold emails already drawn in later waves: remove every base email of any wave
    allbase = E.load_base(include_dev=True)
    pool = pool[~norm(pool.text).isin(set(norm(allbase.text)))]
    if a.n_phish_new > len(pool):
        sys.exit(f"only {len(pool)} new phishing emails left")
    N = pool.sample(n=a.n_phish_new, random_state=SEED).reset_index(drop=True)
    N["base_id"] = range(1_100_000, 1_100_000 + len(N))
    N["source"] = "A"
    P = pd.concat([old, N], ignore_index=True)
    if a.n_phish_total and a.n_phish_total < len(P):
        P = P.sample(n=a.n_phish_total, random_state=SEED).sort_values("base_id").reset_index(drop=True)

    allr = pd.concat([L.reindex(columns=E.COLS), P.reindex(columns=E.COLS)], ignore_index=True)
    allr["text"] = allr.text.astype(str)
    allr.to_csv(OUT, index=False)
    print(f"{OUT}: legitimate {int((allr.y == 0).sum())} (Enron) | phishing {int((allr.y == 1).sum())} "
          f"(random subset of {len(old)} existing base + {len(N)} new)")
    E.log(f"Source C with Phi-4: drew legit {len(L)} (Enron), phishing {len(P)} ({len(old)} old base + {len(N)} new) | seed {SEED} | c_phi4_input.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--n-legit", type=int, default=2600)
    d.add_argument("--n-phish-new", type=int, default=1700)
    d.add_argument("--n-phish-total", type=int, default=3100, help="random subset (seed 42) of old base + new phishing emails")
    a = ap.parse_args()
    {"draw": draw}[a.cmd](a)
