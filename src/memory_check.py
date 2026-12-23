#!/usr/bin/env python3
"""Longest-input memory test for one checkpoint, on DEVELOPMENT data and synthetic worst cases only
(no test email is used). Runs the six prompts over:
  - the 12 longest development emails (by characters) from pilot_set.csv, dev_B_pool.csv, dev_c_base.csv;
  - three synthetic worst cases of 3,000 characters (the longest allowed length) built to produce many tokens:
    random letters and digits, symbols, and non-Latin text.
The allocator is capped at GPU_CAP_GIB (default 24) for Hugging Face checkpoints. It reports peak memory, the
longest prompt in tokens, calls with TOO_LONG (more than the 4,096-token context; never silently truncated),
out-of-memory failures and invalid answers.

  $env:GPU_CAP_GIB = "24"
  python src/memory_check.py --model gemma4_31b
Needs PHISHING_ROOT. Output: outputs/memcheck_<model>.csv (run it again to resume; delete the file to redo).
"""
import argparse
import os
import random
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402
import pilot_detector as D  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")


def synthetic(n=3000, seed=42):
    rnd = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    sym = "#$%&*+=<>~^|\\/@_-;:,.!?()[]{}"
    cyr = "".join(chr(c) for c in range(0x0410, 0x0450))
    cjk = "".join(chr(c) for c in range(0x4E00, 0x4E00 + 400))
    mk = lambda alpha, sep: " ".join("".join(rnd.choice(alpha) for _ in range(rnd.randint(2, 6))) for _ in range(n))[:n]
    return [("random letters and digits", mk(letters, " ")), ("symbols", mk(sym + letters[:10], " ")),
            ("non-Latin text", mk(cyr + cjk, " "))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["hf", "llamacpp", "dummy"])
    ap.add_argument("--n-long", type=int, default=12)
    a = ap.parse_args()
    parts = []
    for f in ("pilot_set.csv", "dev_B_pool.csv", "dev_c_base.csv"):
        path = os.path.join(CLEAN, f)
        if os.path.exists(path):
            d = pd.read_csv(path)
            parts.append(pd.DataFrame({"text": d["text"], "from": f}))
        else:
            print(f"{f}: not found, skipped")
    items = []
    if parts:
        allr = pd.concat(parts, ignore_index=True)
        allr = allr.assign(n=allr.text.str.len()).sort_values("n", ascending=False).drop_duplicates("text").head(a.n_long)
        items += [("dev-long", f"L{i}", 0, t) for i, t in enumerate(allr.text)]
    items += [("synthetic", f"S{i}", 0, t) for i, (_, t) in enumerate(synthetic())]
    sp = os.path.join(CLEAN, "memory_check_set.csv")
    pd.DataFrame(items, columns=["source", "id", "y", "text"]).to_csv(sp, index=False)
    out = os.path.join(ROOT, "outputs", f"memcheck_{a.model}.csv")
    cap = os.environ.get("GPU_CAP_GIB", "24")
    print(f"memory check {a.model}: {len(items)} inputs x 6 prompts | allocator cap {cap} GiB (Hugging Face runs)")
    try:
        D.cmd_run(SimpleNamespace(model=a.model, pilot_set=sp, out=out, prompts="P1,P2,P3,P4,P5,P6", limit=0,
                                  backend=a.backend, fallback=False))
    except Exception as e:  # noqa: BLE001
        if "out of memory" in repr(e).lower():
            sys.exit(f"OUT OF MEMORY under the {cap} GiB cap: {e!r}\nThis checkpoint does not fit a 24 GB card with these inputs.")
        raise
    d = pd.read_csv(out)
    print(f"\nrows {len(d)} | peak {d.peak_gib.max():.1f} GiB (cap {cap}) | longest prompt {d.n_prompt_tokens.max()} tokens "
          f"| TOO_LONG {(d.raw == 'TOO_LONG').sum()} | OOM_CAP {(d.raw == 'OOM_CAP').sum()} | invalid {int((1 - d.valid).sum())}")
    print(d.groupby("source").agg(prompt_tokens_max=("n_prompt_tokens", "max"), peak_gib=("peak_gib", "max"),
                                  latency_mean=("latency_s", "mean"), invalid=("valid", lambda v: int((1 - v).sum()))).round(2).to_string())
    D.log(f"memory check {a.model} | peak {d.peak_gib.max():.2f} GiB | longest {d.n_prompt_tokens.max()} tokens | "
          f"TOO_LONG {(d.raw == 'TOO_LONG').sum()} | cap {cap}")


if __name__ == "__main__":
    main()
