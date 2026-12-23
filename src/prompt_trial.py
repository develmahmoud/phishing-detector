#!/usr/bin/env python3
"""Trial of a better rewriting instruction on development emails (not test emails).

The first audit (2026-12-23) found that rewrites of legitimate mailing-list threads merge speakers and drop facts.
This trial rewrites 100 development legitimate Source A emails with an improved instruction (src/prompt_r2.txt),
applies rules v3/v4 plus the proposed rule v5, compares with the standard prompt on the same emails, and writes a
40-pair audit sheet for a human check. Nothing here touches the test pool.

  python src/prompt_trial.py prepare
  python src/extend_source_c.py rewrite --file E:\\phishing-study\\data_clean\\prompt_trial_input.csv --prompt-file src\\prompt_r2.txt --max-new 1200   # GPU
  python src/prompt_trial.py finish
"""
import glob
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extend_source_c as E  # noqa: E402
import rewrite_audit as R  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
PART = os.path.join(CLEAN, "partitions")
OUTD = os.path.join(ROOT, "outputs")
INPUT = os.path.join(CLEAN, "prompt_trial_input.csv")
TRIAL_AUD = os.path.join(ROOT, "audit_trial")
N, N_AUDIT = 100, 40


def prepare():
    parts = []
    for n in ("dev_fit", "dev_threshold"):
        x = pd.read_csv(os.path.join(PART, f"{n}.csv"))
        parts.append(x[(x.source == "A") & (x.y == 0)].assign(partition=n))
    a = pd.concat(parts, ignore_index=True).sample(n=N, random_state=42).reset_index(drop=True)
    a["base_id"] = range(800000, 800000 + len(a))
    a[["base_id", "id", "partition", "y", "text", "cluster"]].to_csv(INPUT, index=False)
    print(f"{INPUT}: {len(a)} development legitimate emails")


def evaluate(inp, rew, tag):
    m = inp.merge(rew, on="base_id")
    rows = []
    for _, r in m.iterrows():
        t, _ = E.tidy(r["raw"], r["text"])
        f1, _n = E.check(r["text"], t)
        f5 = E.check_v5(r["text"], t)
        rows.append(dict(id=r["id"], base_id=r["base_id"], original=r["text"], rewrite=t, f1=f1, f5=f5))
    d = pd.DataFrame(rows)
    d["quoted"] = d.original.str.contains(r"(?:^|\s)>\s?\S|wrote:|said:|On .{5,60} wrote", regex=True)
    d["ok34"] = d.f1.map(len) == 0
    d["ok345"] = d.ok34 & (d.f5.map(len) == 0)
    print(f"\n{tag}: {len(d)} rewrites | pass v3/v4: {int(d.ok34.sum())} | pass v3/v4 + v5: {int(d.ok345.sum())}")
    print("  quoted originals:", int(d.quoted.sum()), "| pass v3/v4+v5 quoted:", int(d[d.quoted].ok345.sum()),
          "not quoted:", int(d[~d.quoted].ok345.sum()))
    reasons = {}
    for fl in list(d.f1) + list(d.f5):
        for x in fl:
            reasons[x] = reasons.get(x, 0) + 1
    print("  flags:", reasons)
    return d


def finish():
    inp = pd.read_csv(INPUT)
    files = glob.glob(os.path.join(OUTD, "rewrites_prompt_trial_input*_p*.csv"))
    if not files:
        sys.exit("trial rewrites not found. Run the GPU step first.")
    new = pd.read_csv(files[0]).drop_duplicates("base_id", keep="last")[["base_id", "raw"]]
    d_new = evaluate(inp, new, "improved prompt (R2)")
    # same emails with the standard prompt, if they were rewritten earlier (development top-up)
    master = os.path.join(CLEAN, "dev_rewrite_input.csv")
    old_f = os.path.join(OUTD, "rewrites_dev_rewrite_input.csv")
    if os.path.exists(master) and os.path.exists(old_f):
        mm = pd.read_csv(master)[["base_id", "id"]].rename(columns={"base_id": "old_id"})
        o = pd.read_csv(old_f)[["base_id", "raw"]].rename(columns={"base_id": "old_id"})
        o = mm.merge(o, on="old_id")
        o = inp[["base_id", "id"]].merge(o[["id", "raw"]], on="id")
        if len(o):
            evaluate(inp[inp.id.isin(o.id)], o[["base_id", "raw"]], "standard prompt, same emails")
    ok = d_new[d_new.ok345]
    if len(ok) < N_AUDIT:
        print(f"only {len(ok)} pairs pass the automatic rules; audit sheet uses all of them")
    s = ok.sample(n=min(N_AUDIT, len(ok)), random_state=42).reset_index(drop=True)
    s["pair_no"] = range(1, len(s) + 1)
    s["y"] = 0
    os.makedirs(TRIAL_AUD, exist_ok=True)
    s[["pair_no", "base_id", "id", "quoted"]].to_csv(os.path.join(TRIAL_AUD, "trial_key.csv"), index=False)
    R.write_xlsx(s, os.path.join(TRIAL_AUD, "trial_reviewer1.xlsx"), 1)
    print(f"\naudit sheet with {len(s)} pairs (quoted originals: {int(s.quoted.sum())}): {TRIAL_AUD}\\trial_reviewer1.xlsx")


if __name__ == "__main__":
    {"prepare": prepare, "finish": finish}[sys.argv[1] if len(sys.argv) > 1 else "prepare"]()
