#!/usr/bin/env python3
"""Small trial: can the rewriter (Phi-4) rewrite PHISHING emails? Development data only (dev_fit partition, no test email).

  python src/phish_trial.py prepare
  python src/extend_source_c.py rewrite --file E:\\phishing-study\\data_clean\\phishing_trial_input.csv --prompt-file src\\prompt_r3.txt --rewriter microsoft/phi-4 --retries 2   # GPU
  python src/phish_trial.py finish r3_mphi4_retry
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
INPUT = os.path.join(CLEAN, "phishing_trial_input.csv")
AUD = os.path.join(ROOT, "audit_phishing_trial")
N_AUDIT = 40


def prepare():
    p = pd.read_csv(os.path.join(CLEAN, "partitions", "dev_fit.csv"))
    p = p[(p.source == "A") & (p.y == 1)].copy()
    p["len"] = p.text.str.len()
    p["band"] = pd.qcut(p.len, 3, labels=["short", "medium", "long"])
    a = pd.concat([p[p.band == b].sample(n=n, random_state=42) for b, n in (("short", 34), ("medium", 33), ("long", 33))])
    a = a.sample(frac=1, random_state=42).reset_index(drop=True)
    a["base_id"] = range(800000, 800000 + len(a))
    if "user" not in a.columns:
        a["user"] = ""
    a[["base_id", "id", "y", "text", "band", "user"]].to_csv(INPUT, index=False)
    print(f"{INPUT}: {len(a)} phishing emails from dev_fit (Source A)")


def finish():
    stem = sys.argv[2] if len(sys.argv) > 2 else None
    inp = pd.read_csv(INPUT)
    f = os.path.join(OUTD, "rewrites_phishing_trial_input" + (f"_pprompt_{stem}" if stem else "") + ".csv")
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
    d["refusal"] = d.f1.map(lambda x: "refusal" in x)
    print(f"\nPhishing trial ({stem}): {len(d)} rewrites | refusals: {int(d.refusal.sum())} | pass v3/v4: {int(d.ok34.sum())} | pass all checks: {int(d.ok345.sum())}")
    print("pass all checks by length:", d.groupby("band").ok345.agg(["sum", "count"]).to_dict("index"))
    reasons = {}
    for fl in list(d.f1) + list(d.f5):
        for x in fl:
            reasons[x] = reasons.get(x, 0) + 1
    print("flags:", reasons)
    ok = d[d.ok345]
    s = ok.sample(n=min(N_AUDIT, len(ok)), random_state=42).reset_index(drop=True)
    s["pair_no"] = range(1, len(s) + 1)
    s["y"] = 1
    os.makedirs(AUD, exist_ok=True)
    R.write_xlsx(s, os.path.join(AUD, f"phishing_trial_reviewer1{'_' + stem if stem else ''}.xlsx"), 1)
    print(f"\naudit sheet with {len(s)} pairs: {AUD}  (contains email text: send privately only)")


if __name__ == "__main__":
    {"prepare": prepare, "finish": finish}[sys.argv[1] if len(sys.argv) > 1 else "prepare"]()
