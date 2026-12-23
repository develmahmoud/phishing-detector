#!/usr/bin/env python3
"""Small trial on the Enron legitimate pool before the full rewriting (development use only, no test email).

Takes 100 Enron emails (stratified by length: 34 short, 33 medium, 33 long; seed 42), rewrites them with the STANDARD
prompt (unchanged), applies rules v3/v4 and the proposed v5, reports pass rates by length, and writes a 40-pair audit
sheet (strict scoring 0/1/2) for a human check.

  python src/enron_trial.py prepare
  python src/extend_source_c.py rewrite --file E:\\phishing-study\\data_clean\\enron_trial_input.csv        # GPU
  python src/enron_trial.py finish
Second round with a trial instruction (file src/prompt_r3.txt):
  python src/extend_source_c.py rewrite --file E:\\phishing-study\\data_clean\\enron_trial_input.csv --prompt-file src\\prompt_r3.txt
  python src/enron_trial.py finish r3
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import entity_check as EC  # noqa: E402
import extend_source_c as E  # noqa: E402
import rewrite_audit as R  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
OUTD = os.path.join(ROOT, "outputs")
POOL = os.path.join(CLEAN, "enron_pool.csv")
INPUT = os.path.join(CLEAN, "enron_trial_input.csv")
AUD = os.path.join(ROOT, "audit_enron_trial")
N_AUDIT = 40


def prepare():
    p = pd.read_csv(POOL)
    p["len"] = p.text.str.len()
    p["band"] = pd.qcut(p.len, 3, labels=["short", "medium", "long"])
    parts = []
    for band, n in (("short", 34), ("medium", 33), ("long", 33)):
        parts.append(p[p.band == band].sample(n=n, random_state=42))
    a = pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)
    a["base_id"] = range(700000, 700000 + len(a))
    a["id"] = a.enron_id
    a[["base_id", "id", "y", "text", "band", "user"]].to_csv(INPUT, index=False)
    cuts = p.len.quantile([1 / 3, 2 / 3]).round().astype(int).tolist()
    print(f"{INPUT}: {len(a)} Enron emails (length bands split at {cuts[0]} and {cuts[1]} characters)")


def finish():
    stem = sys.argv[2] if len(sys.argv) > 2 else None
    inp = pd.read_csv(INPUT)
    f = os.path.join(OUTD, "rewrites_enron_trial_input" + (f"_pprompt_{stem}" if stem else "") + ".csv")
    if not os.path.exists(f):
        sys.exit("rewrites not found. Run the GPU step first.")
    rew = pd.read_csv(f).drop_duplicates("base_id", keep="last")[["base_id", "raw"]]
    m = inp.merge(rew, on="base_id")
    rows = []
    for _, r in m.iterrows():
        t, _ = E.tidy(r["raw"], r["text"])
        f1, _n = E.check(r["text"], t)
        f5 = E.check_v5(r["text"], t) + EC.check_entities(r["text"], t)
        rows.append(dict(id=r["id"], base_id=r["base_id"], band=r["band"], original=r["text"], rewrite=t, f1=f1, f5=f5))
    d = pd.DataFrame(rows)
    d["ok34"] = d.f1.map(len) == 0
    d["ok345"] = d.ok34 & (d.f5.map(len) == 0)
    print(f"\nEnron trial, {'prompt ' + stem if stem else 'standard prompt'}: {len(d)} rewrites | pass v3/v4: {int(d.ok34.sum())} | pass v3/v4 + v5 + names/numbers: {int(d.ok345.sum())}")
    print("pass v3/v4 + v5 by length:", d.groupby("band").ok345.agg(["sum", "count"]).to_dict("index"))
    reasons = {}
    for fl in list(d.f1) + list(d.f5):
        for x in fl:
            reasons[x] = reasons.get(x, 0) + 1
    print("flags:", reasons)
    ok = d[d.ok345]
    if len(ok) < N_AUDIT:
        print(f"only {len(ok)} pairs pass the automatic rules; audit sheet uses all of them")
    s = ok.sample(n=min(N_AUDIT, len(ok)), random_state=42).reset_index(drop=True)
    s["pair_no"] = range(1, len(s) + 1)
    s["y"] = 0
    os.makedirs(AUD, exist_ok=True)
    s[["pair_no", "base_id", "id", "band"]].to_csv(os.path.join(AUD, f"enron_trial_key{'_' + stem if stem else ''}.csv"), index=False)
    R.write_xlsx(s, os.path.join(AUD, f"enron_trial_reviewer1{'_' + stem if stem else ''}.xlsx"), 1)
    print(f"\naudit sheet with {len(s)} pairs: {AUD}")


if __name__ == "__main__":
    {"prepare": prepare, "finish": finish}[sys.argv[1] if len(sys.argv) > 1 else "prepare"]()
