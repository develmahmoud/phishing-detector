#!/usr/bin/env python3
"""Full test run: one checkpoint at a time over the FROZEN test pool, six frozen prompts.

Gates (the run refuses to start unless all hold):
  1. protocol/test_pool_manifest.json exists and every test file still matches its SHA-256 hash
     (made by `freeze_test_pool.py freeze`, after the rewrite audit).
  2. protocol/prompts_frozen.json exists and the six prompt hashes in src/prompts.py match it
     (made by `run_test.py freeze-prompts`, after the development work on prompts is finished).

  python src/run_test.py freeze-prompts                 # once, before any test inference
  python src/run_test.py build                          # writes data_clean/test_run_set.csv (also done by `run`)
  python src/run_test.py run --model mistral_small_32   # resumable: rerun the same command after an interruption
  python src/run_test.py status                         # progress and time left per checkpoint
  python src/pilot_detector.py summary --file outputs/test_<model>.csv   # quick per-cell table

Order of emails: A and C pairs and B (and D) emails are interleaved in one seed-42 order, so that an
interrupted or shortened run still covers every source and class evenly and A/C pairs stay together.
Each email is run with all six prompts before the next one. Each cell is run once; nothing is re-run
because of its result. Needs PHISHING_ROOT.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402
import prompts as P  # noqa: E402
import freeze_test_pool as F  # noqa: E402
import pilot_detector as D  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
PROT = os.path.join(ROOT, "protocol")
MAN = os.path.join(PROT, "test_pool_manifest.json")
PFROZEN = os.path.join(PROT, "prompts_frozen.json")
RUNSET = os.path.join(CLEAN, "test_run_set.csv")
SEED = 42
PIDS = list(P.PROMPTS)


def prompt_hashes():
    return {k: P.prompt_hash(k) for k in PIDS}


def cmd_freeze_prompts(a):
    os.makedirs(PROT, exist_ok=True)
    if os.path.exists(PFROZEN) and not a.force:
        sys.exit(f"{PFROZEN} exists. The prompts are already frozen; changing them needs a logged deviation (use --force only then).")
    rec = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": F.git_commit(),
           "boundary": P.BOUNDARY, "hashes": prompt_hashes()}
    json.dump(rec, open(PFROZEN, "w"), indent=1)
    D.log(f"prompts frozen | {rec['hashes']} | commit {rec['git_commit']}")
    print("Prompts frozen:", rec["hashes"])


def gate_prompts():
    if not os.path.exists(PFROZEN):
        sys.exit("The prompts are not frozen yet. Run: python src/run_test.py freeze-prompts")
    rec = json.load(open(PFROZEN))
    now = prompt_hashes()
    if rec["hashes"] != now:
        diff = [k for k in now if rec["hashes"].get(k) != now[k]]
        sys.exit(f"Prompts differ from the frozen record: {diff}. Restore src/prompts.py or log a deviation.")


def gate_pool():
    if not os.path.exists(MAN):
        sys.exit("The test pool is not frozen. Run the audit, then: python src/freeze_test_pool.py freeze")
    man = json.load(open(MAN))
    for f, info in man["files"].items():
        path = os.path.join(CLEAN, f)
        if not os.path.exists(path) or F.sha256(path) != info["sha256"]:
            sys.exit(f"Test file {f} is missing or changed since the freeze. Run: python src/freeze_test_pool.py verify")
    return man


def build_set(man):
    parts = []
    for f in man["files"]:
        src = f.split("_")[1]                      # source_A_final_v2.csv -> A
        d = pd.read_csv(os.path.join(CLEAN, f))
        key = d["base_id"].astype(int) if "base_id" in d.columns else pd.Series(range(len(d)))
        d = pd.DataFrame({"source": src, "id": src + key.astype(str), "y": d["y"].astype(int), "text": d["text"], "_k": key})
        parts.append(d)
    out = []
    for d in parts:
        # seed-42 rank of each key; A and C share keys, so the same key gets the same rank in both
        ks = sorted(d["_k"].unique())
        rank = pd.Series(range(len(ks)), index=pd.Series(ks).sample(frac=1, random_state=SEED).values)
        d = d.assign(_pos=d["_k"].map(rank) / max(len(ks) - 1, 1))
        out.append(d)
    allr = pd.concat(out, ignore_index=True)
    allr["_s"] = allr["source"].map({"A": 0, "C": 1, "B": 2, "D": 3})
    allr = allr.sort_values(["_pos", "_s"], kind="stable").drop(columns=["_k", "_pos", "_s"]).reset_index(drop=True)
    assert allr["id"].is_unique, "ids are not unique"
    allr.to_csv(RUNSET, index=False)
    print(f"{RUNSET}: {len(allr)} emails", allr.groupby(["source", "y"]).size().to_dict())
    return allr


def cmd_build(a):
    gate_pool()
    build_set(json.load(open(MAN)))


def cmd_run(a):
    man = gate_pool()
    gate_prompts()
    if not os.path.exists(RUNSET):
        build_set(man)
    rs = pd.read_csv(RUNSET)
    runset = RUNSET
    if a.sources:
        keep = a.sources.upper().split(",")
        rs = rs[rs["source"].isin(keep)]
        runset = os.path.join(CLEAN, f"test_run_set_{''.join(keep)}.csv")
        rs.to_csv(runset, index=False)
    n = len(rs)
    out = os.path.join(ROOT, "outputs", f"test_{a.model}.csv")
    D.log(f"test run {a.model} | pool manifest {man['created']} commit {man['git_commit']} | "
          f"{n} emails x {len(PIDS)} prompts | sources {a.sources or 'all'} | prompts frozen | output {out}")
    D.cmd_run(SimpleNamespace(model=a.model, pilot_set=runset, out=out, prompts=",".join(PIDS),
                              limit=a.limit, backend=a.backend, fallback=a.fallback))


def cmd_status(a):
    specs = json.load(open(os.path.join(HERE, "models.json")))
    n = len(pd.read_csv(RUNSET)) * len(PIDS) if os.path.exists(RUNSET) else None
    print(f"calls per checkpoint: {n}")
    tot_left = 0
    for k in specs:
        f = os.path.join(ROOT, "outputs", f"test_{k}.csv")
        if not os.path.exists(f):
            print(f"  {k:20s} not started")
            tot_left += n or 0
            continue
        d = pd.read_csv(f, usecols=["latency_s"])
        left = (n - len(d)) if n else 0
        tot_left += left
        print(f"  {k:20s} {len(d):7d} done | mean {d.latency_s.mean():.2f} s | left {left:7d} calls = {left * d.latency_s.mean() / 3600:.1f} h")
    if n:
        print(f"calls left over all checkpoints: {tot_left}")


# Supervisor's priority order (2026-12-21): official Qwen, Gemma, Mistral on A and C; then B; then the abliterated
# Qwen and Inkling; then D (if available). Seconds per call are the pilot means (an estimate, not a result).
PLAN = [("1", ["qwen35_27b", "gemma4_31b", "mistral_small_32"], "A,C"),
        ("2", ["qwen35_27b", "gemma4_31b", "mistral_small_32"], "B"),
        ("3", ["qwen35_27b_abl", "inkling2_mini_abl"], "A,B,C"),
        ("4", ["qwen35_27b", "gemma4_31b", "mistral_small_32", "qwen35_27b_abl", "inkling2_mini_abl"], "D")]
PILOT_S = {"qwen35_27b": 1.22, "qwen35_27b_abl": 1.14, "mistral_small_32": 0.68, "gemma4_31b": 0.99,
           "inkling2_mini_abl": 0.44}


def cmd_plan(a):
    per = 2000 * len(PIDS)            # calls per source per checkpoint
    tot = 0.0
    print("Run order (priority) with estimated hours at the pilot speeds:")
    for ph, models, srcs in PLAN:
        n_src = len(srcs.split(","))
        h = sum(PILOT_S[m] * per * n_src for m in models) / 3600
        tot += h
        print(f"  phase {ph}: sources {srcs:6s} models {', '.join(models)}  ~{h:.1f} h")
        for m in models:
            print(f"      python src\\run_test.py run --model {m} --sources {srcs}")
    print(f"total ~{tot:.0f} h (about {tot / 24:.1f} GPU days) at the pilot speeds; budget 3 GPU days = 72 h. "
          f"Real speed on longer test emails may differ; check `status` after the first hours.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    f = s.add_parser("freeze-prompts"); f.add_argument("--force", action="store_true")
    s.add_parser("build")
    r = s.add_parser("run"); r.add_argument("--model", required=True)
    r.add_argument("--backend", choices=["hf", "llamacpp", "dummy"]); r.add_argument("--fallback", action="store_true")
    r.add_argument("--sources", help="for example A,C (first priority) or B; default all sources in the pool")
    r.add_argument("--limit", type=int, default=0, help="only the first N emails (smoke test; do not use for the real run)")
    s.add_parser("status")
    s.add_parser("plan")
    a = p.parse_args()
    {"freeze-prompts": cmd_freeze_prompts, "build": cmd_build, "run": cmd_run, "status": cmd_status,
     "plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    main()
