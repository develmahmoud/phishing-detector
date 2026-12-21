#!/usr/bin/env python3
"""Extend Source B (E-PhishLLM) from 500 to 1,000 emails per class and build a development pool.

The cleaning rules are the ones of the data preparation notebook (protocol section 6), copied unchanged.
After cleaning, the emails of each class are shuffled with seed 42, exactly as `build()` did in that
notebook, so the shuffled order is the same and the first 500 per class are the existing test emails.

  rows    0 to  499 per class  existing Source B test emails (must match data_clean/source_B.csv)
  rows  500 to  999 per class  development pool (includes the 25 per class used in the pilot, pilot_B.csv)
  rows 1000 to 1499 per class  the 500 added test emails per class

So the added test emails cannot overlap with the development pool or with the pilot.

  python src/extend_source_b.py --raw data_raw/ephishllm/ephishLLM.json

Needs PHISHING_ROOT (project folder with data_clean/). Writes to data_clean/:
  source_B_final_v2.csv   2,000 test emails (columns of source_B.csv plus wave)
  dev_B_pool.csv          1,000 development emails (500 per class), columns text,y,pool_row
  and to protocol/: data_provenance_B_v2.csv (emails left after each rule), source_B_v2_report.txt
Standard checks are printed and saved in the report. Nothing here is run on a detector.
"""
import argparse
import json
import os
import re
import sys

import pandas as pd
from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0
ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
PROT = os.path.join(ROOT, "protocol")
SEED = 42
N_V1, N_DEV, N_ADD = 500, 500, 500

# ---- cleaning rules, copied from the data preparation notebook (cells 9 and 15) ---------------------------
STOP = set("the to and of a in is you your that for it we this be are have with on not will as or if please our by from at an can".split())
EMBEDDED = re.compile(r"(?i)content-type:.*(?:mime-version|content-transfer-encoding)|(?:mime-version|content-transfer-encoding).*content-type:")
LEAK = re.compile(r"(?i)\[[^\[\]]*(?:fake|malicious|phish)[^\[\]]*\]")
LOG = []


def _phone(m):
    s = m.group()
    digits = re.sub(r"\D", "", s)
    if re.match(r"\d{4}-\d{2}-\d{2}", s) or not 9 <= len(digits) <= 15:
        return s
    return "[PHONE_NUMBER]"


def mask(text):
    text = str(text).replace("[FILE]", "[URL]")
    text = re.sub(r"(?i)\b(?:https?://|ftp://|www\.)[^\s<>\"')\]]+", "[URL]", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[EMAIL_ADDRESS]", text)
    text = re.sub(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)", _phone, text)
    text = re.sub(r"<(\[(?:URL|EMAIL_ADDRESS)\])>", r"\1", text)
    text = re.sub(r"(?:\[URL\]\s*){2,}", "[URL] ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_english(text):
    try:
        return detect(text[:1000]) == "en"
    except Exception:
        return False


def readable(t):
    words = re.findall(r"[a-z']+", t.lower())
    if len(words) < 50:
        return True
    variety = len(set(words[:100])) / len(words[:100])
    common = sum(w in STOP for w in words) / len(words)
    return variety >= 0.35 and common >= 0.05


def ephish_tokens(text):
    def repl(m):
        inner = m.group(1).lower()
        if "@" in inner or "email" in inner or "e-mail" in inner:
            return "[EMAIL_ADDRESS]"
        if re.search(r"link|url|http|www|portal|\.[a-z]{2,4}\b", inner):
            return "[URL]"
        return "[" + m.group(1).strip() + "]"
    return re.sub(r"<<\s*([^<>]{1,60}?)\s*>>", repl, str(text))


def clean(df, name, text_col="body"):
    def step(rule, d, keep=None):
        if keep is not None:
            d = d[keep]
        LOG.append({"collection": name, "rule": rule, "emails_left": len(d)})
        return d
    d = step("parsed", df.copy())
    d["text"] = d[text_col].astype(str).map(mask)
    d = step("drop bodies under 50 or over 3,000 characters", d, d.text.str.len().between(50, 3000))
    d = step("drop bodies with embedded mail headers", d, ~d.text.str.contains(EMBEDDED))
    d = step("drop bodies with no readable message", d, d.text.map(readable))
    d = step("drop bodies with label-revealing generator placeholders", d, ~d.text.str.contains(LEAK))
    d = step("drop non-English", d, d.text.map(is_english))
    d = step("drop exact duplicates", d, ~d.duplicated("text"))
    return d.reset_index(drop=True)
# ------------------------------------------------------------------------------------------------------------


def describe(d):
    return {"n": len(d), "median_chars": int(d.text.str.len().median()),
            "share_URL": round(float(d.text.str.contains(r"\[URL\]").mean()), 3)}


def near_duplicates(a, b, thr=0.9, limit=4000):
    """Count emails in `a` whose nearest neighbour in `b` has TF-IDF cosine similarity >= thr (report only)."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        return None
    a, b = a.head(limit), b.head(limit)
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(pd.concat([a, b]))
    s = (v.transform(a) @ v.transform(b).T).tocsr()
    return int((s.max(axis=1).toarray().ravel() >= thr).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="path to ephishLLM.json (commit 3ff53fb)")
    ap.add_argument("--v1", default=os.path.join(CLEAN, "source_B.csv"), help="the existing 500 per class test file")
    ap.add_argument("--pilot-b", default=os.path.join(CLEAN, "pilot_B.csv"), help="the pilot's Source B emails")
    ap.add_argument("--out-dir", default=CLEAN)
    a = ap.parse_args()
    os.makedirs(PROT, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)

    eph = pd.DataFrame(json.load(open(a.raw, encoding="utf-8")))
    eph = eph[eph.Language == "en"]
    eph = eph.assign(body=eph.Body.map(ephish_tokens))
    pools = {}
    for y, name in ((1, "E-PhishLLM phishing"), (0, "E-PhishLLM legitimate")):
        d = clean(eph[eph.type == y], name)
        d = d.sample(frac=1, random_state=SEED).reset_index(drop=True)        # same call as build() in the notebook
        pools[y] = d
        print(f"{name}: {len(d)} clean emails")
    report = []

    # ---- checks against what already exists -------------------------------------------------------------
    v1 = pd.read_csv(a.v1)
    for y in (0, 1):
        same = pools[y].text.iloc[:N_V1].reset_index(drop=True).equals(
            v1[v1.y == y].text.reset_index(drop=True))
        report.append(f"first {N_V1} of class {y} identical to {os.path.basename(a.v1)} (same order): {same}")
        if not same:
            sys.exit(f"STOP: the first {N_V1} emails of class {y} do not match {a.v1}. The cleaning or the shuffle "
                     "differs from the original run (package versions?). Do not use the new files; send this message back.")
    pilot = pd.read_csv(a.pilot_b) if os.path.exists(a.pilot_b) else None

    # ---- split ------------------------------------------------------------------------------------------
    v1_ids = v1.groupby("y").base_id.apply(list).to_dict()
    test_parts, dev_parts = [], []
    for y in (1, 0):
        d = pools[y]
        dev = d.iloc[N_V1:N_V1 + N_DEV]
        add = d.iloc[N_V1 + N_DEV:N_V1 + N_DEV + N_ADD]
        assert len(dev) == N_DEV and len(add) == N_ADD, f"class {y}: not enough clean emails"
        old = v1[v1.y == y].assign(wave="v1")
        new = pd.DataFrame({"text": add.text.values, "y": y, "origin": "ephishLLM.json", "year": float("nan"),
                            "n_attachments": 0, "source": "B", "wave": "v2"})
        test_parts += [old, new]
        dev_parts.append(pd.DataFrame({"text": dev.text.values, "y": y, "pool_row": range(N_V1, N_V1 + N_DEV)}))
    test = pd.concat(test_parts, ignore_index=True)
    ids = list(range(len(test)))
    keep_old = test.wave == "v1"
    test.loc[keep_old, "base_id"] = test.loc[keep_old, "base_id"].astype(int)        # existing ids 0..999 stay
    test.loc[~keep_old, "base_id"] = range(1000, 1000 + int((~keep_old).sum()))
    test["base_id"] = test.base_id.astype(int)
    dev = pd.concat(dev_parts, ignore_index=True)

    # ---- checks on the result ---------------------------------------------------------------------------
    assert test.base_id.is_unique and len(test) == 2 * (N_V1 + N_ADD)
    assert test.groupby("y").size().eq(N_V1 + N_ADD).all() and dev.groupby("y").size().eq(N_DEV).all()
    assert not set(test.text) & set(dev.text), "test and development pool overlap"
    assert test.text.is_unique and dev.text.is_unique
    if pilot is not None:
        in_dev = pilot.text.isin(set(dev.text)).mean()
        in_test = pilot.text.isin(set(test.text)).sum()
        report.append(f"pilot_B emails found in the development pool: {in_dev:.0%}; found in the test file: {in_test}")
        assert in_test == 0, "pilot emails are in the test file"
    for y, nm in ((0, "legitimate"), (1, "phishing")):
        t_old, t_new, dv = test[(test.y == y) & (test.wave == "v1")], test[(test.y == y) & (test.wave == "v2")], dev[dev.y == y]
        report.append(f"{nm}: v1 test {describe(t_old)} | added test {describe(t_new)} | dev pool {describe(dv)} | "
                      f"all clean {describe(pools[y])}")
        nd = near_duplicates(t_new.text, pd.concat([t_old.text, dv.text]))
        report.append(f"{nm}: added test emails with a TF-IDF near-duplicate (cosine >= 0.9) in the v1 test or the dev pool: {nd}")
        nd2 = near_duplicates(dv.text, t_old.text)
        report.append(f"{nm}: dev-pool emails with a near-duplicate (cosine >= 0.9) in the v1 test: {nd2}")

    test.to_csv(os.path.join(a.out_dir, "source_B_final_v2.csv"), index=False)
    dev.to_csv(os.path.join(a.out_dir, "dev_B_pool.csv"), index=False)
    # leftover emails (rows 1500 onward per class): training data for baselines, never used as test or development
    left = pd.concat([pools[y].iloc[N_V1 + N_DEV + N_ADD:].assign(y=y, pool_row=lambda d: range(N_V1 + N_DEV + N_ADD, N_V1 + N_DEV + N_ADD + len(d)))
                      for y in (0, 1)], ignore_index=True)
    left[["text", "y", "pool_row"]].to_csv(os.path.join(a.out_dir, "train_B_pool.csv"), index=False)
    report.append(f"train_B_pool.csv (leftover, rows 1500 onward): {left.groupby('y').size().to_dict()}")
    pd.DataFrame(LOG).to_csv(os.path.join(PROT, "data_provenance_B_v2.csv"), index=False)
    with open(os.path.join(PROT, "source_B_v2_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report))
    print(pd.DataFrame(LOG).to_string())
    print("\nwritten: source_B_final_v2.csv (%d rows), dev_B_pool.csv (%d rows)" % (len(test), len(dev)))


if __name__ == "__main__":
    main()
