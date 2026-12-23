#!/usr/bin/env python3
"""Compare two result files of the same inputs: python src/compare_logp.py old.csv new.csv  (max absolute difference of log-probabilities)."""
import sys
import pandas as pd
a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
m = a.merge(b, on=["prompt_id", "id"], suffixes=("_old", "_new"))
m = m[m.logp_phish_old.notna() & m.logp_phish_new.notna()]
print(f"rows compared {len(m)}")
for c in ("logp_phish", "logp_legit", "logp1_phish", "logp1_legit"):
    print(f"  {c}: max abs diff {(m[c + '_old'] - m[c + '_new']).abs().max():.5f}")
print("same predictions:", int((m.pred_old.fillna(-1) == m.pred_new.fillna(-1)).sum()), "of", len(m))
