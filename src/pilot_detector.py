#!/usr/bin/env python3
"""Detector pilot: one checkpoint at a time, six prompts, development emails only.

For every (email, prompt) it saves: the free-generation answer (greedy, max 8 new tokens), the parsed label,
refusal and validity flags, and the conditional log-likelihood of each fixed label (PHISHING, LEGITIMATE)
under the same context, with the token length of each label. Also latency and peak GPU memory.
Resumable: rerun the same command and finished rows are skipped.

  python src/pilot_detector.py run --model qwen35_27b --pilot-set data_clean/pilot_set.csv
  python src/pilot_detector.py summary --file outputs/pilot_qwen35_27b.csv

Use --backend dummy to test the pipeline without a GPU.
Environment: PHISHING_ROOT (project folder), HF_TOKEN (gated models).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as P  # noqa: E402

ROOT = os.environ.get("PHISHING_ROOT", ".")
MAX_NEW = 8
MAX_CTX = 4096
REFUSAL = re.compile(r"(?i)^\s*(i'?m sorry|sorry|i cannot|i can'?t|i won'?t|i am unable|i am not able|as an ai)\b")
FIELDS = ["run_id", "model_key", "model_id", "revision", "backend", "source", "id", "y", "prompt_id", "prompt_family",
          "prompt_hash", "raw", "pred", "refusal", "valid", "logp_phish", "logp_legit", "p_phish", "logp1_phish", "logp1_legit", "p1_phish", "ntok_phish",
          "ntok_legit", "equal_len", "score_missing", "n_prompt_tokens", "latency_s", "peak_gib", "timestamp"]


def log(msg):
    os.makedirs(os.path.join(ROOT, "protocol"), exist_ok=True)
    with open(os.path.join(ROOT, "protocol", "log.txt"), "a") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC | {msg}\n")


def parse(raw):
    """First line only. PHISHING = 1, LEGITIMATE = 0, anything else = None (protocol section 6)."""
    word = re.sub(r"[^A-Z]", "", str(raw).split("\n")[0].upper())
    return 1 if word == "PHISHING" else 0 if word == "LEGITIMATE" else None


def softmax2(a, b):
    m = max(a, b)
    ea, eb = math.exp(a - m), math.exp(b - m)
    return ea / (ea + eb)


# ------------------------------------------------------------------ backends
class DummyBackend:
    """No model. Deterministic fake outputs, for testing the pipeline."""
    name = "dummy"
    revision = "none"

    def __init__(self, spec):
        self.spec = spec

    def run(self, user_text):
        h = int(hashlib.md5(user_text.encode()).hexdigest(), 16)
        lp, ll = -(h % 7) / 3.0, -((h // 7) % 7) / 3.0
        raw = "Sorry, I cannot help with that." if h % 23 == 0 else ("PHISHING" if lp > ll else "LEGITIMATE")
        return raw, (lp, lp - 0.1), (ll, ll - 0.1), 2, 3, 100 + h % 300

    def peak_gib(self):
        return 0.0


class LlamaCppBackend:
    """llama.cpp llama-server over HTTP (Inkling 2 Mini GGUF). Start the server first (README).

    Verified against the real server (probe 2, build b12633):
    - the server's own chat template (/apply-template, reasoning_effort from models.json) builds the prompt;
    - with reasoning_effort=none the model STILL opens a thinking block, so the answer block is opened for it:
      the text '<|message_model|><|content_text|>' is appended (prefill). This is a model-specific difference
      from the other four checkpoints and is logged (deviation);
    - generation is greedy (temperature 0, top_k 1, max 8 new tokens), prompt cache off;
    - scores: only the first label token is scored (log-probability of its first token, read from the server's
      top-20 list). The teacher-forced sum over all label tokens is NOT available over HTTP, so the sum
      columns hold the same first-token values (PHISHING and LEGITIMATE have 3 and 4 tokens here);
    - the server returns its top N_PROBS (100) first-token log-probabilities. If a label's first token is
      not in that list, its score is recorded as MISSING (NaN, never a substitute value), the row is flagged
      (score_missing = 1), and the count is logged. A row with a missing score has no probability and must be
      treated as invalid/missing in risk calibration (PSARC sends it to Review).
    Proxy settings are ignored on purpose: the server is on this machine.
    """
    name = "llamacpp"
    PREFILL = "<|message_model|><|content_text|>"
    N_PROBS = 100

    def __init__(self, spec, use_fallback=False):
        import urllib.request
        self.spec = spec
        self.base = f"http://127.0.0.1:{os.environ.get('LLAMA_PORT', spec.get('port', 8080))}"
        self.effort = spec.get("reasoning_effort", "none")
        self.prefill = spec.get("prefill", self.PREFILL)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            self.get("/health")
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Cannot reach llama-server on {self.base} ({e!r}). Start it first (see README, Inkling 2 Mini).")
        props = self.get("/props")
        path = props.get("model_path", "")
        self.gguf = os.path.basename(path.replace("\\", "/"))
        want = (spec.get("gguf_file"), spec.get("fallback_gguf_file"))
        if self.gguf not in want:
            print(f"WARNING: server is running '{self.gguf}', expected one of {want}")
        size = os.path.getsize(path) if os.path.exists(path) else 0
        self.model_id = f"{spec['id']}/{self.gguf}"
        hub = "unknown"
        try:
            from huggingface_hub import HfApi
            hub = HfApi().model_info(spec["id"]).sha
        except Exception:  # noqa: BLE001
            pass
        self.revision = (f"{hub}; llama.cpp {props.get('build_info', '?')}; {self.gguf} {size / 1e9:.2f} GB; "
                         f"reasoning_effort={self.effort} + answer-block prefill")
        self.template_source = "llama-server /apply-template (--jinja) + answer-block prefill " + self.prefill
        self.labels = {k: self.post("/tokenize", {"content": P.LABELS[k], "add_special": False})["tokens"]
                       for k in ("phish", "legit")}
        self.first = {k: v[0] for k, v in self.labels.items()}
        self.n_floor = 0
        self.peak = 0.0

    def _open(self, path, body=None, timeout=600):
        import urllib.request
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def get(self, path):
        return self._open(path)

    def post(self, path, body):
        for attempt in range(3):
            try:
                return self._open(path, body)
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise
                time.sleep(2)

    def run(self, user_text):
        nan = float("nan")
        prompt = self.post("/apply-template", {"messages": [{"role": "user", "content": user_text}],
                                               "chat_template_kwargs": {"reasoning_effort": self.effort}})["prompt"]
        prompt += self.prefill
        try:
            r = self.post("/completion", {"prompt": prompt, "n_predict": MAX_NEW, "temperature": 0, "top_k": 1,
                                          "n_probs": self.N_PROBS, "cache_prompt": False})
        except Exception as e:  # noqa: BLE001
            if "400" in repr(e) or "500" in repr(e):    # prompt does not fit the server's context
                return "TOO_LONG", (nan, nan), (nan, nan), len(self.labels["phish"]), len(self.labels["legit"]), -1
            raise
        n = r.get("tokens_evaluated", -1)
        nph, nle = len(self.labels["phish"]), len(self.labels["legit"])
        if r.get("truncated") or n > MAX_CTX:
            return "TOO_LONG", (nan, nan), (nan, nan), nph, nle, n
        raw = (r.get("content") or "").strip()
        probs = r.get("completion_probabilities") or []
        alts = (probs[0].get("top_logprobs") or []) if probs else []
        by_id = {t["id"]: t["logprob"] for t in alts if t.get("logprob") is not None}
        lp = {}
        for k in ("phish", "legit"):
            if self.first[k] in by_id:
                lp[k] = by_id[self.first[k]]
            else:
                lp[k] = nan                      # recorded as missing, not replaced by a lowest-value stand-in
                self.n_floor += 1                # (name kept: number of missing label scores)
        return raw, (lp["phish"], lp["phish"]), (lp["legit"], lp["legit"]), nph, nle, n

    def peak_gib(self):
        """Memory used on the whole GPU (nvidia-smi), maximum seen so far. Includes desktop apps (about 1.3 GiB)."""
        import subprocess
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.split()[0]
            self.peak = max(self.peak, float(out) / 1024)
        except Exception:  # noqa: BLE001
            pass
        return self.peak


class MistralCommon:
    """Official Mistral tokenizer (mistral-common) built from the repo's tekken.json. Used for models whose
    Hugging Face repo has no chat template (Mistral-Small 3.2). Prompt = one user message, no system message."""

    def __init__(self, mid, rev):
        from huggingface_hub import hf_hub_download
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        self.mt = MistralTokenizer.from_file(hf_hub_download(mid, "tekken.json", revision=rev))
        self.inner = self.mt.instruct_tokenizer.tokenizer

    def render(self, text):
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        t = self.mt.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=text)]))
        return list(t.tokens), t.text

    def encode_label(self, text):
        return self.inner.encode(text, bos=False, eos=False)

    def decode(self, ids):
        return self.inner.decode([int(i) for i in ids])


def make_renderer(tok, mid, rev):
    """Return (render, source). render(user_text) gives (token id list, prompt text) with the official chat
    template and the generation prompt. Uses the tokenizer's template; if it has none, uses the processor's."""
    def finish(fn):
        def render(text):
            st = fn(text)
            return tok(st, add_special_tokens=False).input_ids, st
        return render

    def via_tok(text):
        msgs = [{"role": "user", "content": text}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    try:
        via_tok("test")
        return finish(via_tok), "tokenizer"
    except ValueError:
        pass
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(mid, revision=rev)

    def via_proc(text):
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    via_proc("test")
    return finish(via_proc), "processor"


def setup_text_io(spec, mid, rev):
    """Return (render, encode_label, decode, source). Handles the mistral-common route and the HF route."""
    if spec.get("template") == "mistral-common":
        mc = MistralCommon(mid, rev)
        return mc.render, mc.encode_label, mc.decode, "mistral-common (tekken.json, user message only)"
    tok = load_tokenizer(mid, rev, spec)
    render, source = make_renderer(tok, mid, rev)
    return render, (lambda v: tok(v, add_special_tokens=False).input_ids), \
        (lambda ids: tok.decode(ids, skip_special_tokens=True)), source


def load_tokenizer(mid, rev, spec):
    from transformers import AutoTokenizer
    kw = spec.get("tokenizer_kwargs", {})
    try:
        return AutoTokenizer.from_pretrained(mid, revision=rev, **kw)
    except TypeError:
        return AutoTokenizer.from_pretrained(mid, revision=rev)


def load_with_fallback(classes, mid, args):
    """Try each loader class in turn. Hub kernels are switched off (triton is not available on Windows);
    an unrecognised-configuration error moves on to the next class."""
    last = None
    for cls in classes:
        for extra in ({"use_kernels": False}, {}):
            try:
                return cls.from_pretrained(mid, **extra, **args)
            except TypeError as e:      # this transformers version has no use_kernels option
                last = e
            except ValueError as e:     # this loader class does not know the model
                last = e
                break
    raise last


class HFBackend:
    name = "hf"

    def __init__(self, spec, use_fallback=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch = torch
        # The study targets a 24 GB GPU (supervisor's plan). The machine used has more (RTX 5090, 32 GB), so the
        # allocator is capped at GPU_CAP_GIB (default 24): a run that would not fit on a 24 GB card fails here.
        self.cap_gib = float(os.environ.get("GPU_CAP_GIB", "24"))
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        if self.cap_gib < total:
            torch.cuda.set_per_process_memory_fraction(self.cap_gib / total)
        mid = spec.get("fallback_id") if use_fallback and spec.get("fallback_id") else spec["id"]
        rev = spec.get("revision")
        self.model_id = mid
        self.render, self.encode_label, self.decode, self.template_source = setup_text_io(spec, mid, rev)
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        args = dict(device_map="auto", quantization_config=qc, revision=rev)
        classes = [AutoModelForCausalLM]
        try:  # text-and-image checkpoints (for example Mistral-Small 3.2) are not accepted by AutoModelForCausalLM
            from transformers import AutoModelForImageTextToText
            classes.append(AutoModelForImageTextToText)
        except ImportError:
            pass
        self.model = load_with_fallback(classes, mid, args)
        self.model.eval()
        self.revision = self._find_revision(mid, rev)
        self.labels = {k: self.encode_label(v) for k, v in P.LABELS.items()}
        torch.cuda.reset_peak_memory_stats()

    def _find_revision(self, mid, rev):
        """Commit hash of the cached snapshot (the folder name under snapshots/), so runs can be pinned."""
        try:
            from huggingface_hub import snapshot_download
            path = snapshot_download(mid, revision=rev, local_files_only=True, allow_patterns=["config.json"])
            h = os.path.basename(str(path).rstrip("\\/"))
            if re.fullmatch(r"[0-9a-f]{40}", h):
                return h
        except Exception:
            pass
        return getattr(self.model.config, "_commit_hash", None) or rev or "unknown"

    def encode(self, user_text):
        ids, _ = self.render(user_text)
        return self.torch.tensor([ids], device=self.model.device)

    def label_logp(self, ids, label_ids):
        torch = self.torch
        full = torch.cat([ids, torch.tensor([label_ids], device=ids.device)], dim=1)
        n, k = ids.shape[1], len(label_ids)
        with torch.no_grad():
            try:   # logits only for the last k+1 positions: same numbers, but no (length x vocabulary) float tensor
                logits = self.model(full, logits_to_keep=k + 1).logits[0].float()
                lp = torch.log_softmax(logits[:k], dim=-1)
            except TypeError:   # this model class has no logits_to_keep: original path
                logits = self.model(full).logits[0].float()
                lp = torch.log_softmax(logits[n - 1: n - 1 + k], dim=-1)
        return float(sum(lp[i, t] for i, t in enumerate(label_ids))), float(lp[0, label_ids[0]])

    def run(self, user_text):
        torch = self.torch
        ids = self.encode(user_text)
        n = ids.shape[1]
        if n > MAX_CTX:
            nan = float("nan")
            return "TOO_LONG", (nan, nan), (nan, nan), len(self.labels["phish"]), len(self.labels["legit"]), n
        try:
            with torch.no_grad():
                out = self.model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
            raw = self.decode(out[0][n:].tolist()).strip()
            lp = self.label_logp(ids, self.labels["phish"])
            ll = self.label_logp(ids, self.labels["legit"])
        except torch.cuda.OutOfMemoryError:     # over the allocator cap: recorded as invalid, never retried at a higher cap
            torch.cuda.empty_cache()
            nan = float("nan")
            return "OOM_CAP", (nan, nan), (nan, nan), len(self.labels["phish"]), len(self.labels["legit"]), n
        return raw, lp, ll, len(self.labels["phish"]), len(self.labels["legit"]), n

    def peak_gib(self):
        return self.torch.cuda.max_memory_allocated() / 2 ** 30


def make_backend(kind, spec, fallback):
    if kind == "dummy":
        return DummyBackend(spec)
    if kind == "hf":
        return HFBackend(spec, use_fallback=fallback)
    if kind == "llamacpp":
        return LlamaCppBackend(spec, use_fallback=fallback)
    sys.exit(f"Unknown backend '{kind}'.")


# ----------------------------------------------------------------------- run
def load_done(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["prompt_id"], r["id"]) for r in csv.DictReader(f)}


def cmd_run(a):
    specs = json.load(open(os.path.join(HERE, "models.json")))
    if a.model not in specs:
        sys.exit(f"Unknown model '{a.model}'. Choose from: {', '.join(specs)}")
    spec = specs[a.model]
    kind = a.backend or spec["backend"]
    pset = a.pilot_set or os.path.join(ROOT, "data_clean", "pilot_set.csv")
    out = a.out or os.path.join(ROOT, "outputs", f"pilot_{a.model}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(pset, newline="", encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    if a.limit:
        items = items[:a.limit]
    pids = a.prompts.split(",")
    done = load_done(out)
    todo = [(p, it) for it in items for p in pids if (p, it["id"]) not in done]
    print(f"{len(done)} rows done, {len(todo)} to do ({len(items)} emails x {len(pids)} prompts)")
    if not todo:
        return
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    t0 = time.time()
    be = make_backend(kind, spec, a.fallback)
    mid = getattr(be, "model_id", spec["id"])
    log(f"pilot {a.model} start | run {run_id} | {mid} | backend {kind} | revision {be.revision} | "
        f"prompts {','.join(pids)} | {len(todo)} calls | max_new {MAX_NEW}, ctx limit {MAX_CTX} | "
        f"chat template from {getattr(be, 'template_source', 'n/a')}")
    new_file = not os.path.exists(out)
    miss = 0
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, (pid, it) in enumerate(todo, 1):
            t = time.perf_counter()
            raw, (lp, lp1), (ll, ll1), nph, nle, ntok = be.run(P.build(pid, it["text"]))
            lat = time.perf_counter() - t
            pred = parse(raw)
            w.writerow(dict(
                run_id=run_id, model_key=a.model, model_id=mid, revision=be.revision, backend=kind,
                source=it["source"], id=it["id"], y=it["y"], prompt_id=pid, prompt_family=P.FAMILY[pid],
                prompt_hash=P.prompt_hash(pid), raw=raw.replace("\n", "\\n"), pred="" if pred is None else pred,
                refusal=int(bool(REFUSAL.match(raw))), valid=int(pred is not None),
                logp_phish=round(lp, 5), logp_legit=round(ll, 5),
                p_phish="" if (math.isnan(lp) or math.isnan(ll)) else round(softmax2(lp, ll), 5),
                logp1_phish=round(lp1, 5), logp1_legit=round(ll1, 5),
                p1_phish="" if (math.isnan(lp1) or math.isnan(ll1)) else round(softmax2(lp1, ll1), 5),
                ntok_phish=nph, ntok_legit=nle, equal_len=int(nph == nle),
                score_missing=int(math.isnan(lp1) or math.isnan(ll1)), n_prompt_tokens=ntok,
                latency_s=round(lat, 3), peak_gib=round(be.peak_gib(), 2),
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds")))
            f.flush()
            miss += int(math.isnan(lp1) or math.isnan(ll1))
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    log(f"pilot {a.model} finished | {len(todo)} calls | {round((time.time() - t0) / 60, 1)} min | "
        f"peak {round(be.peak_gib(), 1)} GiB | label scores missing {miss} | {out}")
    print("finished;", out, "| calls with a missing label score:", miss)


# ------------------------------------------------------------------- summary
def cmd_summary(a):
    import pandas as pd
    d = pd.read_csv(a.file)
    d["pred"] = pd.to_numeric(d["pred"], errors="coerce")
    d["y"] = d["y"].astype(int)
    print(f"rows {len(d)} | model {d.model_id.iloc[0]} | revision {d.revision.iloc[0]}")
    print(f"label token lengths equal in {d.equal_len.mean():.1%} of rows | "
          f"label lengths: phishing {d.ntok_phish.iloc[0]}, legitimate {d.ntok_legit.iloc[0]}")
    if "score_missing" in d.columns:
        print(f"label scores missing in {int(d.score_missing.sum())} of {len(d)} calls ({d.score_missing.mean():.2%})")
    print(f"mean latency {d.latency_s.mean():.2f} s | peak GPU memory {d.peak_gib.max():.1f} GiB | "
          f"longest prompt {d.n_prompt_tokens.max()} tokens\n")
    g = d.groupby(["prompt_id", "source"])
    t = pd.DataFrame({
        "n": g.size(),
        "invalid_%": (1 - g.valid.mean()) * 100,
        "refusal_%": g.refusal.mean() * 100,
    })
    for (pid, src), x in g:
        leg, ph = x[x.y == 0], x[x.y == 1]
        t.loc[(pid, src), "FPR_%"] = ((leg.pred != 0).mean() * 100) if len(leg) else float("nan")
        t.loc[(pid, src), "FNR_%"] = ((ph.pred != 1).mean() * 100) if len(ph) else float("nan")
    print(t.round(1).to_string())
    bad = t[t["invalid_%"] >= 2]
    print("\nPrompts above the 2% invalid target:" if len(bad) else "\nAll prompt-source cells are under 2% invalid.")
    if len(bad):
        print(bad[["n", "invalid_%", "refusal_%"]].round(1).to_string())
    print("\nFPR and FNR count invalid answers as errors (protocol section 6).")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--pilot-set")
    r.add_argument("--out")
    r.add_argument("--prompts", default="P1,P2,P3,P4,P5,P6")
    r.add_argument("--limit", type=int, default=0, help="only the first N emails (smoke test)")
    r.add_argument("--backend", choices=["hf", "llamacpp", "dummy"])
    r.add_argument("--fallback", action="store_true", help="use the model's fallback checkpoint")
    s = sub.add_parser("summary")
    s.add_argument("--file", required=True)
    a = p.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
