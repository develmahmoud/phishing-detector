#!/usr/bin/env python3
"""Leakage check and freeze of the test pool (supervisor's plan: freeze before inference, deduplicate across all splits).

  python src/freeze_test_pool.py check            # report only; nothing is written except the report
  python src/freeze_test_pool.py freeze           # same checks, then write the manifest with file hashes
  python src/freeze_test_pool.py verify           # later: do the files still match the manifest?

What it checks (all from files in PHISHING_ROOT/data_clean):
  1. shape: rows and class balance of each test file; ids unique; Source A and Source C pair up by base_id
  2. exact overlap (lower-cased, whitespace collapsed) between every test file and every development or training file,
     and between test files of different sources (A and C are rewrites of each other and are not compared)
  3. near duplicates: TF-IDF cosine similarity >= 0.9 between a test email and a development/training email, and
     between test emails of different sources (reported with counts and examples; decide by hand what to move)
  4. near duplicates inside each test file (counts only; they show templates and campaigns)
`freeze` stops with an error if any exact overlap is found. Near duplicates are reported, not blocked: a person decides.
The manifest (protocol/test_pool_manifest.json) records file hashes (SHA-256), row counts, the date and the git commit.
Run `freeze` only after the rewrite audit has passed and the prompts are fixed.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
PROT = os.path.join(ROOT, "protocol")
TEST = {"A": "source_A_final_v2.csv", "B": "source_B_final_v2.csv", "C": "source_C_final_v2.csv", "D": "source_D_final.csv"}
# development and training files; a missing file is reported and skipped
def _latest_pool():
    import glob
    w = sorted(glob.glob(os.path.join(CLEAN, "baseline_train_after_w*.csv")),
               key=lambda q: int(re.search(r"after_w(\d+)", q).group(1)))
    return os.path.basename(w[-1]) if w else "baseline_train_after_w2.csv"


OTHER = {"dev_B": "dev_B_pool.csv", "dev_AC_base": "dev_c_base.csv", "pilot": "pilot_set.csv",
         "A_pool": _latest_pool(), "train_B": "train_B_pool.csv",
         "part_dev_fit": "partitions/dev_fit.csv", "part_dev_threshold": "partitions/dev_threshold.csv",
         "part_train": "partitions/train.csv"}
THR = 0.9


def norm(t):
    return re.sub(r"\s+", " ", str(t).strip().lower())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def load(files, base):
    out = {}
    for k, f in files.items():
        p = os.path.join(base, f)
        if os.path.exists(p):
            d = pd.read_csv(p)
            col = "text" if "text" in d.columns else None
            if col is None:
                print(f"  {f}: no text column, skipped")
                continue
            d["_norm"] = d.text.map(norm)
            out[k] = d
        else:
            print(f"  {f}: not found, skipped")
    return out


def near_pairs(a, b, thr=THR, same=False, chunk=500):
    """(i, j, sim) with cosine >= thr between texts of a and b (a vs a if same, each pair once, no self)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    if len(a) == 0 or len(b) == 0:
        return []
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(list(a) + ([] if same else list(b)))
    xa, xb = v.transform(a), v.transform(b)
    res = []
    for s in range(0, xa.shape[0], chunk):
        m = (xa[s:s + chunk] @ xb.T).tocoo()
        for i, j, x in zip(m.row, m.col, m.data):
            if x >= thr and not (same and (s + i) >= j):
                res.append((s + int(i), int(j), float(x)))
    return res


def run_checks(a):
    tests, others = load(TEST, CLEAN), load(OTHER, CLEAN)
    report, problems = [], 0
    report.append("1. SHAPE")
    for k, d in tests.items():
        cls = d.groupby("y").size().to_dict() if "y" in d.columns else {}
        uniq = d._norm.is_unique
        report.append(f"  test {k}: {len(d)} rows, classes {cls}, texts unique: {uniq}")
        if not uniq:
            problems += 1
    if "A" in tests and "C" in tests:
        ok = set(tests["A"].base_id) == set(tests["C"].base_id) and tests["A"].base_id.is_unique
        report.append(f"  A and C pair up by base_id: {ok}")
        problems += 0 if ok else 1
    if "D" not in tests:
        report.append("  test D: not present (the plan makes D contingent on availability)")
    report.append("\n2. EXACT OVERLAP")
    names = list(tests)
    for k in names:
        for o, d in others.items():
            n = len(set(tests[k]._norm) & set(d._norm))
            report.append(f"  test {k} vs {o}: {n}")
            problems += n
    for i, k in enumerate(names):
        for k2 in names[i + 1:]:
            if {k, k2} == {"A", "C"}:
                continue
            n = len(set(tests[k]._norm) & set(tests[k2]._norm))
            report.append(f"  test {k} vs test {k2}: {n}")
            problems += n
    report.append(f"\n3. NEAR DUPLICATES (TF-IDF cosine >= {THR}); report only")
    try:
        for k in names:
            for o, d in others.items():
                pr = near_pairs(tests[k]._norm.tolist(), d._norm.tolist())
                report.append(f"  test {k} vs {o}: {len(pr)} pairs, {len({i for i, _, _ in pr})} test emails affected")
                for i, j, x in sorted(pr, key=lambda t: -t[2])[:2]:
                    report.append(f"      sim {x:.3f}: test '{tests[k]._norm.iloc[i][:80]}' | other '{d._norm.iloc[j][:80]}'")
        for i, k in enumerate(names):
            for k2 in names[i + 1:]:
                if {k, k2} == {"A", "C"}:
                    continue
                pr = near_pairs(tests[k]._norm.tolist(), tests[k2]._norm.tolist())
                report.append(f"  test {k} vs test {k2}: {len(pr)} pairs")
        report.append("\n4. NEAR DUPLICATES INSIDE EACH TEST FILE (templates, campaigns)")
        for k in names:
            pr = near_pairs(tests[k]._norm.tolist(), tests[k]._norm.tolist(), same=True)
            report.append(f"  test {k}: {len(pr)} pairs")
    except ImportError:
        report.append("  scikit-learn is not installed: pip install scikit-learn")
    return report, problems, tests


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "freeze", "verify"])
    a = ap.parse_args()
    os.makedirs(PROT, exist_ok=True)
    man_path = os.path.join(PROT, "test_pool_manifest.json")
    if a.cmd == "verify":
        man = json.load(open(man_path))
        bad = 0
        for f, info in man["files"].items():
            now = sha256(os.path.join(CLEAN, f)) if os.path.exists(os.path.join(CLEAN, f)) else None
            ok = now == info["sha256"]
            bad += 0 if ok else 1
            print(("OK      " if ok else "CHANGED ") + f)
        print(f"manifest of {man['created']}, commit {man['git_commit']}: " + ("all files unchanged" if not bad else f"{bad} file(s) differ"))
        sys.exit(1 if bad else 0)
    report, problems, tests = run_checks(a)
    text = "\n".join(report)
    print(text)
    open(os.path.join(PROT, "leakage_report.txt"), "w", encoding="utf-8").write(text + "\n")
    if a.cmd == "freeze":
        if problems:
            sys.exit(f"\nNOT FROZEN: {problems} problem(s) above (exact overlap, duplicates or unpaired files). Fix them first.")
        files = {TEST[k]: {"sha256": sha256(os.path.join(CLEAN, TEST[k])), "rows": int(len(tests[k]))} for k in tests}
        man = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
               "note": "Test pool frozen after the rewrite audit. Any change needs a logged deviation.", "files": files}
        json.dump(man, open(man_path, "w"), indent=1)
        print(f"\nFROZEN. Manifest: {man_path}")
        for f, i in files.items():
            print(f"  {f}  {i['rows']} rows  sha256 {i['sha256']}")
    else:
        print(f"\n{'No blocking problem.' if not problems else str(problems) + ' problem(s) to fix.'} (check only; nothing frozen)")


if __name__ == "__main__":
    main()
