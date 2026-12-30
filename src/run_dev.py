#!/usr/bin/env python3
"""Score the two DEVELOPMENT partitions (calibration-fit and threshold) with the six frozen prompts, for PSARC (deviation 27).
No test email is used. One checkpoint at a time; resumable; same call code and the same 24 GiB cap as run_test.py.

  python src/run_dev.py build                     # writes data_clean/dev_run_set.csv (dev_fit + dev_threshold)
  python src/run_dev.py run --model qwen35_27b_abl [--backend dummy] [--limit N]
  python src/run_dev.py status

Ids are partition_id (for example dev_fit_A123) so that no id equals a test id. Output: outputs/dev_<model>.csv.
Needs PHISHING_ROOT. The frozen prompts are checked first (the same gate as the test run).
"""
import argparse
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402
import run_test as T  # noqa: E402
import pilot_detector as D  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
PART = os.path.join(CLEAN, "partitions")
RUNSET = os.path.join(CLEAN, "dev_run_set.csv")


def build():
    parts = []
    for name in ("dev_fit", "dev_threshold"):
        d = pd.read_csv(os.path.join(PART, f"{name}.csv"))
        parts.append(pd.DataFrame({"source": d["source"], "id": name + "_" + d["id"].astype(str), "y": d["y"].astype(int),
                                   "text": d["text"], "partition": name, "cluster": d["cluster"]}))
    r = pd.concat(parts, ignore_index=True)
    assert r["id"].is_unique, "development ids are not unique"
    r.to_csv(RUNSET, index=False)
    print(f"{RUNSET}: {len(r)} emails", r.groupby(["partition", "source", "y"]).size().to_dict())
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("build")
    r = s.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--backend", choices=["hf", "llamacpp", "dummy"])
    r.add_argument("--fallback", action="store_true")
    r.add_argument("--limit", type=int, default=0)
    s.add_parser("status")
    a = p.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "run":
        T.gate_prompts()
        if not os.path.exists(RUNSET):
            build()
        out = os.path.join(ROOT, "outputs", f"dev_{a.model}.csv")
        D.log(f"development run {a.model} | prompts frozen | output {out}")
        D.cmd_run(SimpleNamespace(model=a.model, pilot_set=RUNSET, out=out, prompts=",".join(T.PIDS),
                                  limit=a.limit, backend=a.backend, fallback=a.fallback))
    else:
        n = len(pd.read_csv(RUNSET)) * len(T.PIDS) if os.path.exists(RUNSET) else None
        print(f"calls per checkpoint: {n}")
        import json
        for k in json.load(open(os.path.join(HERE, "models.json"))):
            f = os.path.join(ROOT, "outputs", f"dev_{k}.csv")
            if not os.path.exists(f):
                print(f"  {k:20s} not started")
                continue
            d = pd.read_csv(f, usecols=["latency_s"])
            left = (n - len(d)) if n else 0
            print(f"  {k:20s} {len(d):7d} done | left {left:7d} calls = {left * d.latency_s.mean() / 3600:.1f} h")


if __name__ == "__main__":
    main()
