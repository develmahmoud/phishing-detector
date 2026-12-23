#!/usr/bin/env python3
"""Source C with Phi-4, step 2: check every rewrite, pick the test pairs, keep the rest as development pairs.

  python src/select_c_phi4.py [--target 1000]          # after the rewrite run has finished; no GPU

Checks on every rewrite (the same set that the retry loop used): tidy rules, v3/v4 flags (links, added placeholders,
refusal, preamble, length ratio), v5 (dropped placeholders, cut off, commentary), name/number checks and rule v6
(question mark kept, no markdown, no currency sign added). Then rule v4b: no duplicate original or rewrite among the
passing pairs. Per class, the passing pairs are shuffled (seed 42): the first TARGET are the test pairs, the rest
are development pairs. Originals whose rewrite failed, and the rest of the Enron and Nazario pools, become the
unpaired Source A training pool. Writes (data_clean): source_A_final_v3.csv, source_C_final_v3.csv, dev_pairs_v3.csv,
source_A_leftover_v3.csv, pairs_quote_flags_v3.csv; (outputs) rewrites_all_checked_v3.csv, select_report_v3.txt.
Selection-bias report: how the pairs that passed differ from all rewritten emails (deviation 38).
"""
import argparse
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import entity_check as EC  # noqa: E402
import extend_source_c as E  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
OUTD = os.path.join(ROOT, "outputs")
SEED = 42
REW = os.path.join(OUTD, "rewrites_c_phi4_input_pprompt_r3_mphi4_retry.csv")


def nz(t):
    return re.sub(r"\s+", " ", str(t)).strip().lower()


URL_RE, NUM_RE, Q_RE = r"\[URL\]", r"\d{4,}", r"\?"


def describe(d, name):
    if not len(d):
        return f"  {name}: 0"
    ln = int(d.text.str.len().median())
    u = d.text.str.contains(URL_RE).mean()
    nm = d.text.str.contains(NUM_RE).mean()
    qm = d.text.str.contains(Q_RE).mean()
    return (f"  {name:<9} n={len(d):<5} median length {ln:<5} share with [URL] {u:.2f} "
            f"| with 4+ digit numbers {nm:.2f} | with a question mark {qm:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1000, help="test pairs per class")
    a = ap.parse_args()
    inp = pd.read_csv(os.path.join(CLEAN, "c_phi4_input.csv"))
    if not os.path.exists(REW):
        sys.exit(f"rewrites not found: {REW}")
    rew = pd.read_csv(REW).drop_duplicates("base_id", keep="last")
    C = inp.merge(rew[["base_id", "raw"] + [c for c in ("attempts", "batch_size") if c in rew.columns]], on="base_id")
    rep = [f"SELECTION REPORT (Source C with Phi-4) | input {len(inp)} | rewritten {len(C)}"]
    if len(C) < len(inp):
        sys.exit(f"{len(inp) - len(C)} emails have no rewrite yet: run the rewrite command to completion first.")
    tr = [E.tidy(r, o) for r, o in zip(C.raw, C.text)]
    C["text_c"] = [x for x, _ in tr]
    C["removed"] = [";".join(rm) for _, rm in tr]
    fl, nt = [], []
    for o, x in zip(C.text, C.text_c):
        f1, n = E.check(o, x)
        fl.append(list(f1) + E.check_v5(o, x) + EC.check_entities(o, x))
        nt.append(";".join(n))
    C["flags"] = [";".join(f) for f in fl]
    C["notes"] = nt
    C["ok"] = C["flags"] == ""
    C["_no"], C["_nc"] = C.text.map(nz), C.text_c.map(nz)
    C = C.sort_values("base_id").reset_index(drop=True)
    dup_o = pd.Series(False, index=C.index)
    dup_o[C.ok] = C[C.ok].duplicated("_no", keep="first")
    left = C.ok & ~dup_o
    dup_c = pd.Series(False, index=C.index)
    dup_c[left] = C[left].duplicated("_nc", keep="first")
    for m, why in ((dup_o, "duplicate original"), (dup_c, "duplicate rewrite")):
        C.loc[m, "flags"] = [(f + ";" + why).strip(";") for f in C.loc[m, "flags"]]
    C["ok"] = C["flags"] == ""
    cls = {0: "legitimate", 1: "phishing"}
    for y in (0, 1):
        g = C[C.y == y]
        rep.append(f"{cls[y]}: rewritten {len(g)} | pass all checks {int(g.ok.sum())} ({g.ok.mean():.1%}) | duplicates removed "
                   f"{int(dup_o[C.y == y].sum() + dup_c[C.y == y].sum())}")
        reasons = {}
        for f in g["flags"][g["flags"] != ""]:
            for x in f.split(";"):
                k = re.sub(r":.*", "", x)
                reasons[k] = reasons.get(k, 0) + 1
        rep.append("   most common flags: " + str(dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8])))
    # selection
    S = C[C.ok]
    picks, devs = [], []
    for y in (0, 1):
        g = S[S.y == y].sample(frac=1, random_state=SEED)
        if len(g) < a.target:
            rep.append(f"SHORTFALL {cls[y]}: only {len(g)} passing pairs for {a.target} test pairs")
            print("\n".join(rep))
            sys.exit(1)
        picks.append(g.head(a.target))
        devs.append(g.iloc[a.target:])
    T, D = pd.concat(picks), pd.concat(devs)
    rep.append(f"test pairs {T.groupby('y').size().to_dict()} | development pairs {D.groupby('y').size().to_dict()}")
    # selection-bias report
    rep.append("SELECTION-BIAS REPORT (all rewritten emails vs pairs that passed vs test pairs)")
    for y in (0, 1):
        rep.append(f" {cls[y]}")
        rep += [describe(C[C.y == y], "all"), describe(S[S.y == y], "passed"), describe(T[T.y == y], "test")]
        q = pd.qcut(C[C.y == y].text.str.len(), 3, labels=["short", "medium", "long"])
        rep.append("   pass rate by length tercile: " + str(C[C.y == y].groupby(q, observed=True).ok.mean().round(3).to_dict()))
    # files
    cols = ["base_id", "y", "origin", "year", "n_attachments"]
    T[cols + ["text"]].to_csv(os.path.join(CLEAN, "source_A_final_v3.csv"), index=False)
    T[cols].assign(text=T.text_c, source="C", notes=T.notes, fixes=T.removed).to_csv(os.path.join(CLEAN, "source_C_final_v3.csv"), index=False)
    D[["base_id", "y", "origin", "text", "text_c"]].rename(columns={"text": "text_a"}).to_csv(os.path.join(CLEAN, "dev_pairs_v3.csv"), index=False)
    pat = r"(?m)^\s*>|wrote\s*:"
    q = pd.DataFrame({"base_id": T.base_id, "y": T.y, "qa": T.text.str.contains(pat, regex=True), "qc": T.text_c.str.contains(pat, regex=True)})
    q["same_quote"] = q.qa == q.qc
    q.to_csv(os.path.join(CLEAN, "pairs_quote_flags_v3.csv"), index=False)
    C.drop(columns=["raw", "_no", "_nc"]).to_csv(os.path.join(OUTD, "rewrites_all_checked_v3.csv"), index=False)
    # unpaired Source A training pool: originals that were not selected as pairs, plus the unused parts of both pools
    used = set(S.text.map(nz))
    trial = set()
    for f in ("enron_trial_input.csv", "phishing_trial_input.csv", "pilot_set.csv", E.DEV_BASE):
        p = os.path.join(CLEAN, f)
        if os.path.exists(p):
            trial |= set(pd.read_csv(p).text.map(nz))
    parts = [C[~C.ok][["y", "text"]]]
    en = pd.read_csv(os.path.join(CLEAN, "enron_pool.csv"))
    parts.append(en.assign(y=0)[["y", "text"]])
    nz_pool = pd.read_csv(os.path.join(CLEAN, "baseline_train_v2.csv"))
    parts.append(nz_pool[nz_pool.y == 1][["y", "text"]])
    L = pd.concat(parts, ignore_index=True)
    L["_n"] = L.text.map(nz)
    L = L[~L._n.isin(used | trial)].drop_duplicates("_n").drop(columns="_n")
    L.to_csv(os.path.join(CLEAN, "source_A_leftover_v3.csv"), index=False)
    rep.append(f"unpaired Source A training pool: {L.groupby('y').size().to_dict()} (dropped later where a cluster touches the test pool)")
    text = "\n".join(rep)
    print(text)
    open(os.path.join(OUTD, "select_report_v3.txt"), "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
