#!/usr/bin/env python3
"""Second Inkling probe: can the answer be forced to start in a plain-text block (no thinking)?

The first probe showed that with reasoning_effort=none the model still opens a thinking block
('<|message_model|><|content_thinking|>The user wants ...'). Here the assistant turn is started for it,
with '<|message_model|><|content_text|>' appended to the server's own prompt, and the first answer
tokens are printed with their probabilities. Standard library only; the emails are made-up examples.

  python src/probe_llamacpp_prefill.py [--port 8080] [--effort none] > probe2_out.txt
"""
import argparse
import json
import math
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as P  # noqa: E402

PREFILL = "<|message_model|><|content_text|>"
EMAILS = {
    "phish": "Dear customer, your account is locked. Verify now at [URL] to avoid closure.",
    "legit": "Hi team, the meeting moved to 3pm on Thursday. Agenda attached. Thanks, Sam",
}


def call(base, path, body=None, timeout=600):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def tops(entry):
    """top alternatives of one generated position, tolerant to the server's field names"""
    alts = entry.get("top_logprobs") or entry.get("top_probs") or []
    out = []
    for t in alts:
        lp = t.get("logprob")
        if lp is None and t.get("prob") is not None:
            lp = math.log(max(t["prob"], 1e-30))
        out.append((t.get("id"), t.get("token"), lp))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--effort", default="none")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    kw = {"reasoning_effort": a.effort}

    r = call(base, "/tokenize", {"content": PREFILL, "add_special": False, "parse_special": True})
    print("=== /tokenize of the prefill text (should be 2 ids if special tokens are parsed) ===")
    print(PREFILL, "->", r.get("tokens"))

    for name, body in EMAILS.items():
        user = P.build("P1", body)
        prompt = call(base, "/apply-template", {"messages": [{"role": "user", "content": user}],
                                                "chat_template_kwargs": kw})["prompt"] + PREFILL
        print(f"\n=== email '{name}': prompt ends with {prompt[-60:]!r}")
        r = call(base, "/completion", {"prompt": prompt, "n_predict": 8, "temperature": 0, "n_probs": 20,
                                       "cache_prompt": False})
        print("generated text:", repr(r.get("content")))
        print("tokens_evaluated:", r.get("tokens_evaluated"), "| timings:",
              {k: round(v, 1) for k, v in (r.get("timings") or {}).items()
               if k in ("prompt_ms", "prompt_per_second", "predicted_ms", "predicted_per_second")})
        probs = r.get("completion_probabilities") or []
        print("n position entries returned:", len(probs))
        for i, e in enumerate(probs[:3]):
            print(f"-- position {i}: chosen id={e.get('id')} token={e.get('token')!r} logprob={e.get('logprob')}")
            for tid, tok, lp in tops(e)[:8]:
                print(f"     id={tid} token={tok!r} logprob={None if lp is None else round(lp, 3)}")
        if probs:
            print("keys of one position entry:", sorted(probs[0].keys()))

    print("\n=== label token ids (from the first probe): PHISHING [145943, 146787, 145972], "
          "LEGITIMATE [147326, 145888, 145910, 146015]")


if __name__ == "__main__":
    main()
