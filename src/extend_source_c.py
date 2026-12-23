#!/usr/bin/env python3
"""Extend Source C (AI rewrites of Source A) towards 1,000 pairs per class.

Same rewriter, prompt, decoding and rules as the Colab notebook 02_generate_source_C
(Mistral-7B-Instruct-v0.3, 4-bit, greedy, 800 new tokens, batches of 8 with a
fallback to 1 on out-of-memory, post-processing rules v3).

Folder layout expected under PHISHING_ROOT (same as on Drive):
  data_clean/  source_A.csv, source_A_extra_base.csv, source_A_final.csv, baseline_train_v2.csv
  outputs/     rewrites.csv, rewrites_extra.csv
  protocol/    log.txt  (appended automatically)

Steps (run in this order):
  python extend_source_c.py draw    --wave 1 --n-legit 1300 --n-phish 1400
  python extend_source_c.py rewrite --wave 1            # long GPU job, resumable
  python extend_source_c.py select  --target 1000
Development emails for detector pilots (never used by `select`):
  python extend_source_c.py draw    --dev --n-legit 80 --n-phish 80
  python extend_source_c.py rewrite --dev       # tidy, check, pick pairs, report shortfall
If select reports a shortfall, run draw/rewrite/select again with --wave 2 and the suggested sizes.

Nothing frozen is overwritten: new files get new names (source_A_final_v2.csv, source_C_final_v2.csv).
Run `rewrite` to completion before `select`: emails are processed shortest first, so a partial run is biased.
"""
import argparse
import glob
import math
import os
import re
import sys
import time
from datetime import datetime, timezone

import pandas as pd

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
OUTD = os.path.join(ROOT, "outputs")
REWRITER = "mistralai/Mistral-7B-Instruct-v0.3"
SEED = 42
BATCH = 8
MAX_NEW = 800
COLS = ["base_id", "text", "y", "origin", "year", "n_attachments", "source"]

REWRITE = """Rephrase the following email content using professional business language and improved grammar while preserving the exact same meaning, context, and all original requests. Do not add any content, headers, subjects, greetings, or signatures not present in the original. Keep the placeholders [URL], [EMAIL_ADDRESS] and [PHONE_NUMBER] exactly as they appear.

{email}

Enhanced content:"""


def log(msg):
    os.makedirs(os.path.join(ROOT, "protocol"), exist_ok=True)
    with open(os.path.join(ROOT, "protocol", "log.txt"), "a") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC | {msg}\n")


# ---------------------------------------------------------------- base emails
def base_files():
    files = [os.path.join(CLEAN, "source_A.csv"), os.path.join(CLEAN, "source_A_extra_base.csv")]
    files += sorted(glob.glob(os.path.join(CLEAN, "source_A_extra_base_w*.csv")))
    return [f for f in files if os.path.exists(f)]


DEV_BASE = "dev_c_base.csv"      # development emails for pilots; never part of the test pool
DEV_REWRITES = "rewrites_dev.csv"


def load_base(include_dev=False):
    files = base_files()
    dev = os.path.join(CLEAN, DEV_BASE)
    if include_dev and os.path.exists(dev):
        files = files + [dev]
    base = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    base["base_id"] = base.base_id.astype(int)
    return base.drop_duplicates("base_id")


def check_mode(a):
    if a.dev == (a.wave is not None):
        sys.exit("Give exactly one of --wave N or --dev.")


def cmd_draw(a):
    check_mode(a)
    label = "dev" if a.dev else f"wave {a.wave}"
    out = os.path.join(CLEAN, DEV_BASE if a.dev else f"source_A_extra_base_w{a.wave}.csv")
    if os.path.exists(out):
        sys.exit(f"{out} already exists: this was drawn before. Use a new --wave number.")
    base = load_base(include_dev=True)
    pool = pd.read_csv(os.path.join(CLEAN, "baseline_train_v2.csv"))
    pool = pool[~pool.text.str.strip().isin(set(base.text.str.strip()))]
    n0, n1 = int((pool.y == 0).sum()), int((pool.y == 1).sum())
    print(f"pool after removing all base emails: legitimate {n0}, phishing {n1}")
    if a.n_legit > n0 or a.n_phish > n1:
        sys.exit("Not enough emails left in the pool for that draw.")
    extra = pd.concat([pool[pool.y == 0].sample(n=a.n_legit, random_state=SEED),
                       pool[pool.y == 1].sample(n=a.n_phish, random_state=SEED)]).reset_index(drop=True)
    nxt = int(base.base_id.max()) + 1
    extra["base_id"] = range(nxt, nxt + len(extra))
    extra = extra.reindex(columns=COLS)
    extra.to_csv(out, index=False)
    rest = pool[~pool.text.str.strip().isin(set(extra.text.str.strip()))]
    rest.to_csv(os.path.join(CLEAN, "baseline_train_after_dev.csv" if a.dev else f"baseline_train_after_w{a.wave}.csv"),
                index=False)
    print("drawn:", extra.groupby("y").size().to_dict(), "| base_id", extra.base_id.min(), "to", extra.base_id.max())
    print("pool left for baseline and development data:", {0: n0 - a.n_legit, 1: n1 - a.n_phish})
    log(f"Source C extension {label}: drew legit {a.n_legit}, phish {a.n_phish} | seed {SEED} | "
        f"{os.path.basename(out)}")


# ------------------------------------------------------------------ rewriting
def run_fallback(df, make_prompt, out_path, ask, oom_exc, on_oom=None, max_new=MAX_NEW, batch_size=BATCH):
    """Resumable batched rewriting. Falls back to batch size 1 when a batch runs out of memory (deviation 12)."""
    cols = ["base_id", "raw", "batch_size"]
    done = pd.read_csv(out_path) if os.path.exists(out_path) else pd.DataFrame(columns=cols)
    if "batch_size" not in done.columns:
        done["batch_size"] = batch_size
    rows, seen = done.to_dict("records"), set(done.base_id)
    todo = df[~df.base_id.isin(seen)]
    items = list(todo.iloc[todo.text.str.len().values.argsort()].itertuples())
    print(f"{len(seen)} already done, {len(items)} to do")
    i = 0
    while i < len(items):
        chunk = items[i:i + batch_size]
        try:
            outs = ask([make_prompt(t.text) for t in chunk], max_new)
            rows += [{"base_id": int(t.base_id), "raw": o, "batch_size": batch_size} for t, o in zip(chunk, outs)]
        except oom_exc:
            if on_oom:
                on_oom()
            log(f"batch of {len(chunk)} ran out of memory; rewriting one at a time (deviation 12)")
            for t in chunk:
                out = ask([make_prompt(t.text)], max_new)[0]
                rows.append({"base_id": int(t.base_id), "raw": out, "batch_size": 1})
                pd.DataFrame(rows).to_csv(out_path, index=False)
        i += batch_size
        pd.DataFrame(rows).to_csv(out_path, index=False)
        if (i // batch_size) % 10 == 0:
            print(f"  {min(i, len(items))}/{len(items)}", flush=True)
    return pd.DataFrame(rows)


def cmd_rewrite(a):
    if not a.file:
        check_mode(a)
    label = os.path.splitext(os.path.basename(a.file))[0] if a.file else ("dev" if a.dev else f"wave {a.wave}")
    if a.sample is not None:
        label += f"_s{a.sample}"
    rewrite_prompt, max_new = REWRITE, MAX_NEW
    if a.prompt_file:                      # trial prompts (development data only)
        rewrite_prompt = open(a.prompt_file, encoding="utf-8").read().strip()
        assert "{email}" in rewrite_prompt, "the prompt file must contain {email}"
        label += "_p" + os.path.splitext(os.path.basename(a.prompt_file))[0]
    if a.max_new:
        max_new = a.max_new
    rewriter = a.rewriter or REWRITER
    if a.rewriter:                          # trial with another rewriting model (development data only)
        label += "_m" + re.sub(r"[^A-Za-z0-9]+", "", a.rewriter.split("/")[-1])
    if a.retries:
        label += "_retry"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    assert torch.cuda.is_available(), "No GPU found"
    gpu = torch.cuda.get_device_name(0)
    mem = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    log(f"extension {label} rewrite start | GPU {gpu} {mem} GiB | torch {torch.__version__} | "
        f"transformers {transformers.__version__} | batch {BATCH}, fallback 1")
    tok = AutoTokenizer.from_pretrained(rewriter)
    load_args = dict(device_map="auto",
                     quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
    try:
        # Newer transformers tries to load Hub speed-up kernels that need triton (not available on Windows).
        # Turning them off keeps the standard layers, as in the Colab runs.
        model = AutoModelForCausalLM.from_pretrained(rewriter, use_kernels=False, **load_args)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(rewriter, **load_args)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    log(f"loaded {rewriter}, 4-bit")

    sampling = [a.sample is not None]

    def ask(prompts, max_new):
        texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in prompts]
        inputs = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            if not sampling[0]:
                out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            else:   # development retries only: sampled, seeded (temperature 0.7, top-p 0.95)
                out = model.generate(**inputs, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.95,
                                     pad_token_id=tok.pad_token_id)
        return [tok.decode(o[inputs.input_ids.shape[1]:], skip_special_tokens=True).strip() for o in out]

    src = a.file or os.path.join(CLEAN, DEV_BASE if a.dev else f"source_A_extra_base_w{a.wave}.csv")
    df = pd.read_csv(src)
    df["base_id"] = df.base_id.astype(int)
    os.makedirs(OUTD, exist_ok=True)
    out_path = os.path.join(OUTD, f"rewrites_{label}.csv" if (a.file or a.sample is not None or a.prompt_file) else (DEV_REWRITES if a.dev else f"rewrites_extra_w{a.wave}.csv"))
    if a.sample is not None:
        torch.manual_seed(a.sample)
    start = time.time()
    log(f"{label} rewrite run | {len(df)} emails | max {max_new} new tokens | prompt {a.prompt_file or 'standard'} | resumable")
    res = run_fallback(df, lambda t: rewrite_prompt.replace("{email}", t), out_path, ask,
                       torch.cuda.OutOfMemoryError, on_oom=torch.cuda.empty_cache, max_new=max_new)
    if a.retries:
        import entity_check
        orig = dict(zip(df.base_id, df.text))

        def flags_for(oid, raw):
            t, _ = tidy(raw, orig[oid])
            f, _n = check(orig[oid], t)
            return f + check_v5(orig[oid], t) + entity_check.check_entities(orig[oid], t)

        res = pd.read_csv(out_path)
        if "attempts" not in res.columns:
            res["attempts"] = 1
        for rnd in range(1, a.retries + 1):
            bad_ids = [int(r.base_id) for r in res.itertuples() if flags_for(int(r.base_id), r.raw)]
            log(f"{label} retry round {rnd}: {len(bad_ids)} of {len(res)} rewrites fail the checks; "
                f"regenerating them (sampled, temperature 0.7, seed {SEED + rnd})")
            if not bad_ids:
                break
            tmp = os.path.join(OUTD, f"rewrites_{label}_round{rnd}.csv")
            torch.manual_seed(SEED + rnd)
            sampling[0] = True
            new = run_fallback(df[df.base_id.isin(bad_ids)], lambda t: rewrite_prompt.replace("{email}", t), tmp, ask,
                               torch.cuda.OutOfMemoryError, on_oom=torch.cuda.empty_cache, max_new=max_new)
            sampling[0] = a.sample is not None
            kept = 0
            for r in new.itertuples():
                i = res.index[res.base_id == int(r.base_id)][0]
                if len(flags_for(int(r.base_id), r.raw)) < len(flags_for(int(r.base_id), res.at[i, "raw"])):
                    res.at[i, "raw"], res.at[i, "attempts"] = r.raw, rnd + 1
                    kept += 1
            res.to_csv(out_path, index=False)
            log(f"{label} retry round {rnd}: {kept} of {len(new)} new rewrites had fewer flags and replaced the old ones")
        left = sum(1 for r in res.itertuples() if flags_for(int(r.base_id), r.raw))
        log(f"{label} after retries: {len(res) - left} of {len(res)} rewrites pass all automatic checks")
        res = pd.read_csv(out_path)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 1)
    log(f"{label} rewrite run finished | {len(res)} rewrites in file | "
        f"{round((time.time() - start) / 60)} min this session | peak GPU memory {peak} GiB")
    print(len(res), "rewrites in file | batch sizes:", res.batch_size.value_counts().to_dict(), "| peak GiB", peak)


# ------------------------------------------- post-processing rules v3 (as in notebook)
GREET = re.compile(r"^(dear|hi|hello|hey|greetings|good (morning|afternoon|evening))\b", re.I)
REFUSAL_START = re.compile(r"(?i)^\s*(i'?m sorry|i cannot|i can'?t|i am unable|i am not able|as an ai)\b")
PREAMBLE = re.compile(r"(?i)^(here is|here's|sure[,!]|certainly[,!]|below is)")
PH = ["[URL]", "[EMAIL_ADDRESS]", "[PHONE_NUMBER]"]


BRACKET = re.compile(r"\[[^\[\]]{3,}\]")

# rule v4: simple fill-in fields that the rewriter invents ("[Your Address]", "[Company Name]") are removed from
# the rewrite, like an added subject line or greeting. Other added bracketed text (notes, "omitted for brevity")
# makes the rewrite ineligible (see check()).
FILLIN = re.compile(r"^\[(your|company|recipient|sender|name|date|insert|contact|phone|address|position|title|city|"
                    r"website|email|full|mailing|job|organization|bank)\b", re.I)


def strip_fillins(text, original):
    have = {re.sub(r"\s+", " ", b).strip().lower() for b in BRACKET.findall(original)}
    n = [0]

    def repl(m):
        b = m.group(0)
        if b.lower() in {x.lower() for x in PH} or re.sub(r"\s+", " ", b).strip().lower() in have or not FILLIN.match(b):
            return b
        n[0] += 1
        return ""
    out = BRACKET.sub(repl, text)
    if n[0]:
        out = re.sub(r"[ \t]+([,.;:!?])", r"\1", out)      # no space before punctuation left behind
        out = re.sub(r"([,;:])\s*(?=[.!?]|$)", "", out)      # a dangling comma or colon at the end
    return out, n[0]


def tidy(raw, original):
    text, removed = str(raw).strip(), []
    lines = text.split("\n")
    first = lines[0].strip()
    orig_start = re.sub(r"\W+", " ", original[:80]).lower()
    if re.match(r"(?i)subject\s*:", first):
        removed.append("subject line"); lines = lines[1:]
    elif PREAMBLE.match(first) and len(first) < 100 and len(lines) > 1:
        removed.append("preamble line"); lines = lines[1:]
    elif (len(first) < 100 and not re.search(r"[.!?,]$", first) and not GREET.match(first)
          and re.sub(r"\W+", " ", first[:25]).lower().strip() not in orig_start and len(lines) > 1):
        removed.append("title line"); lines = lines[1:]
    while lines and not lines[0].strip():
        lines = lines[1:]
    if lines:
        first = lines[0].strip()
        greet = re.match(r"^((dear|hi|hello|hey|greetings)\b[^,\n]{0,60},)\s*", first, re.I)
        if greet and not GREET.search(original[:60].strip()):
            removed.append("added greeting")
            lines[0] = first[greet.end():]
    text, nfill = strip_fillins(" ".join(lines), original)
    if nfill:
        removed.append(f"fill-in field x{nfill}")
    return re.sub(r"\s+", " ", text).strip(), removed


def added_brackets(original, text):
    """Bracketed strings in the rewrite that are not in the original (placeholder tokens excluded)."""
    skip = {p.lower() for p in PH}
    norm = lambda m: re.sub(r"\s+", " ", m).strip().lower()
    have = {norm(m) for m in BRACKET.findall(original)}
    return [m for m in BRACKET.findall(text) if norm(m) not in skip and norm(m) not in have]


def check(original, text):
    flags, notes = [], []
    if REFUSAL_START.match(text[:120]): flags.append("refusal")
    if PREAMBLE.match(text): flags.append("preamble")
    if original.count("[URL]") != text.count("[URL]"): flags.append("url count changed")
    if any(text.count(p) > original.count(p) for p in PH[1:]): flags.append("placeholders added")
    if any(text.count(p) < original.count(p) for p in PH[1:]): notes.append("placeholders dropped")
    # rule v4: no bracketed text that the original does not contain (invented fill-in fields,
    # "[... omitted for brevity]", rewriter notes). The three placeholder tokens are handled above.
    if added_brackets(original, text): flags.append("bracket added")
    r = len(text) / max(len(original), 1)
    if r < 0.3 or r > 3: flags.append("length ratio")
    if len(original.split()) < 30: notes.append("short original")
    return flags, notes


COMMENTARY = re.compile(r"(?i)(this email (does not|doesn'?t) (contain|include)|enhanced content|here is the (rewritten|rephrased|enhanced)|"
                        r"i have (rewritten|rephrased)|the (above|following) (email|text|content) (has been|is)|\(shortened\))")


def check_v5(original, text):
    """Extra checks found by the audit of 2026-12-23 (rule v5, proposed): dropped placeholders, cut-off text and
    commentary about the task. Returns a list of flags."""
    flags = []
    if any(text.count(p) < original.count(p) for p in PH[1:]): flags.append("placeholder dropped")
    tail = re.split(r"[.!?]", text.rstrip())[-1] if text.strip() else ""
    if text.strip() and text.rstrip()[-1] not in ".!?)]\"'\u201d\u2019" and len(tail) > 60: flags.append("cut off")
    if COMMENTARY.search(text) and not COMMENTARY.search(original): flags.append("commentary")
    return flags


# ----------------------------------------------------------------- selection
def load_rewrites():
    parts = []
    r0 = pd.read_csv(os.path.join(OUTD, "rewrites.csv"))
    r0["batch_size"] = 8
    parts.append(r0)
    files = [os.path.join(OUTD, "rewrites_extra.csv")] + sorted(glob.glob(os.path.join(OUTD, "rewrites_extra_w*.csv")))
    for f in files:
        if os.path.exists(f):
            r = pd.read_csv(f)
            r["batch_size"] = r["batch_size"].fillna(8).astype(int) if "batch_size" in r.columns else 8
            parts.append(r)
    rew = pd.concat([p[["base_id", "raw", "batch_size"]] for p in parts], ignore_index=True)
    rew["base_id"] = rew.base_id.astype(int)
    return rew.drop_duplicates("base_id", keep="last")


def cmd_select(a):
    base = load_base()
    rew = load_rewrites()
    C = base.merge(rew, on="base_id")
    print(f"base emails {len(base)} | rewrites {len(rew)} | matched {len(C)}")
    missing = base[~base.base_id.isin(rew.base_id)]
    if len(missing):
        print(f"WARNING: {len(missing)} base emails have no rewrite yet (run `rewrite` to completion first)")
    t = [tidy(r, o) for r, o in zip(C.raw, C.text)]
    C["text_c"] = [x for x, _ in t]
    C["removed"] = [";".join(rm) for _, rm in t]
    c = [check(o, x) for o, x in zip(C.text, C.text_c)]
    C["flags"] = [";".join(f) for f, _ in c]
    C["notes"] = [";".join(n) for _, n in c]
    C["ok"] = [f == "" for f in C["flags"]]
    # rule v4b: no identical original or identical rewrite twice in the pool, and no rewrite identical
    # to a pilot email (the pilot belongs to development data)
    nz = lambda t: re.sub(r"\s+", " ", str(t)).strip().lower()
    C["_no"], C["_nc"] = C.text.map(nz), C.text_c.map(nz)
    C = C.sort_values("base_id").reset_index(drop=True)
    pilot_path = os.path.join(CLEAN, "pilot_set.csv")
    pilot = set(pd.read_csv(pilot_path).text.map(nz)) if os.path.exists(pilot_path) else set()
    # a duplicate only counts against a pair if the earlier copy itself passed the other checks
    dup_o = pd.Series(False, index=C.index)
    dup_o[C.ok] = C[C.ok].duplicated("_no", keep="first")
    dup_c = pd.Series(False, index=C.index)
    left = C.ok & ~dup_o
    dup_c[left] = C[left].duplicated("_nc", keep="first")
    in_p = C._nc.isin(pilot) | C._no.isin(pilot)
    for mask, why in ((dup_o, "duplicate original"), (dup_c, "duplicate rewrite"), (in_p, "in pilot set")):
        C.loc[mask, "flags"] = [(f + ";" + why).strip(";") for f in C.loc[mask, "flags"]]
    C["ok"] = C["flags"] == ""
    print("rule v4 exclusions:", {"bracket added": int(C["flags"].str.contains("bracket added").sum()),
          "duplicate original": int(dup_o.sum()), "duplicate rewrite": int(dup_c.sum()), "in pilot": int(in_p.sum())})
    S = C[C.ok]
    passed, total = S.groupby("y").size(), C.groupby("y").size()
    print("passed checks:", passed.to_dict(), "of", total.to_dict())

    existing = pd.read_csv(os.path.join(CLEAN, "source_A_final.csv"))
    ex_ids = set(existing.base_id.astype(int))
    still_ok = S.base_id.isin(ex_ids).sum()
    if still_ok != len(ex_ids):
        print(f"WARNING: only {still_ok} of {len(ex_ids)} existing final pairs pass the checks now")
    keep = S[S.base_id.isin(ex_ids)]
    new_pool = S[~S.base_id.isin(ex_ids)]
    picks = []
    for cls in [0, 1]:
        need = a.target - int((keep.y == cls).sum())
        got = new_pool[new_pool.y == cls].sample(frac=1, random_state=SEED).head(max(need, 0))
        picks.append(got)
        if len(got) < need:
            rate = passed.get(cls, 0) / max(total.get(cls, 1), 1)
            more = math.ceil((need - len(got)) / max(rate, 0.05) * 1.15)
            print(f"SHORTFALL class {cls}: {need - len(got)} pairs short | pass rate {rate:.1%} | "
                  f"suggested next wave for this class: about {more} emails")
    SEL = pd.concat([keep] + picks, ignore_index=True)
    sizes = SEL.groupby("y").size().to_dict()
    print("final pairs:", sizes, "| existing kept:", len(keep), "| new:", len(SEL) - len(keep))

    share = lambda d: round(d.text.str.contains(r"\[URL\]").mean(), 3)
    print("link share: all base", share(C), "| passed", share(S), "| final", share(SEL))

    SEL[["base_id", "y", "origin", "year", "n_attachments", "text"]].to_csv(
        os.path.join(CLEAN, "source_A_final_v2.csv"), index=False)
    SEL[["base_id", "y", "origin", "year", "n_attachments"]].assign(
        text=SEL["text_c"], source="C", notes=SEL["notes"], fixes=SEL["removed"]).to_csv(os.path.join(CLEAN, "source_C_final_v2.csv"), index=False)
    C.drop(columns=["raw"]).to_csv(os.path.join(OUTD, "rewrites_all_checked_v2.csv"), index=False)

    pat = r"(?m)^\s*>|wrote\s*:"
    q = pd.DataFrame({"base_id": SEL.base_id, "y": SEL.y,
                      "qa": SEL.text.str.contains(pat, regex=True), "qc": SEL.text_c.str.contains(pat, regex=True)})
    q["same_quote"] = q.qa == q.qc
    q.to_csv(os.path.join(CLEAN, "pairs_quote_flags_v2.csv"), index=False)
    print("quoted in A:", q.groupby("y").qa.sum().to_dict(), "| in C:", q.groupby("y").qc.sum().to_dict(),
          "| same quoting status:", q.groupby("y").same_quote.sum().to_dict())
    print("batch size 1 rewrites among final pairs:", int((SEL.batch_size == 1).sum()))
    log(f"Source C v2 selection | passed {S.groupby('y').size().to_dict()} of {total.to_dict()} | "
        f"final {sizes} | source_A_final_v2.csv, source_C_final_v2.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw"); d.add_argument("--wave", type=int, default=None)
    d.add_argument("--dev", action="store_true", help="draw development emails for pilots (kept out of the test pool)")
    d.add_argument("--n-legit", type=int, default=1300); d.add_argument("--n-phish", type=int, default=1400)
    r = sub.add_parser("rewrite"); r.add_argument("--wave", type=int, default=None)
    r.add_argument("--file", help="rewrite the emails of any csv with columns base_id,text (output outputs/rewrites_<name>.csv)")
    r.add_argument("--dev", action="store_true")
    r.add_argument("--prompt-file", default=None, help="trial rewriting prompt (text file with {email}); development data only")
    r.add_argument("--max-new", type=int, default=None, help="override the 800 new-token limit (trial runs only)")
    r.add_argument("--sample", type=int, default=None,
                   help="sampled decoding with this seed (development retries only; test rewrites are greedy)")
    r.add_argument("--retries", type=int, default=0,
                   help="regenerate rewrites that fail the checks (incl. entity_check) up to N times, sampled; output gets _retry in its name")
    r.add_argument("--rewriter", default=None,
                   help="Hugging Face id of another rewriting model (trial runs only; default Mistral-7B-Instruct-v0.3)")
    s = sub.add_parser("select"); s.add_argument("--target", type=int, default=1000)
    a = p.parse_args()
    {"draw": cmd_draw, "rewrite": cmd_rewrite, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
