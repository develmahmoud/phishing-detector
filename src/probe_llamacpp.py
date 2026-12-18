#!/usr/bin/env python3
"""Probe a running llama-server before writing or trusting the Inkling backend. Standard library only.

  1. start the server (see README, section "Inkling 2 Mini")
  2. python src/probe_llamacpp.py [--port 8080] [--effort none]

Prints: server build and context size, the prompt text the server's own chat template produces for P1,
the raw reply of /completion with token probabilities, and the raw reply of /v1/chat/completions with
logprobs. Paste the whole output back. No data files are read; the email is a made-up example.
"""
import argparse
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as P  # noqa: E402


def call(base, path, body=None, timeout=300):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def show(title, obj, limit=2500):
    s = json.dumps(obj, ensure_ascii=False, indent=1) if not isinstance(obj, str) else obj
    print(f"\n=== {title} ===")
    print(s if len(s) <= limit else s[:limit] + f"\n... [{len(s) - limit} more characters cut]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--effort", default="none", help="reasoning_effort passed in each request")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    user = P.build("P1", "Dear customer, your account is locked. Verify now at [URL] to avoid closure.")
    msgs = [{"role": "user", "content": user}]
    kw = {"reasoning_effort": a.effort}

    try:
        props = call(base, "/props")
        keep = {k: props.get(k) for k in ("build_info", "model_path", "total_slots") if k in props}
        gs = props.get("default_generation_settings", {})
        keep["n_ctx"] = gs.get("n_ctx") or gs.get("params", {}).get("n_ctx")
        show("server", keep)
    except Exception as e:  # noqa: BLE001
        print("cannot reach the server on port", a.port, "->", repr(e)[:200])
        return

    prompt = None
    try:
        r = call(base, "/apply-template", {"messages": msgs, "chat_template_kwargs": kw})
        prompt = r.get("prompt")
        print("\n=== the server's own template, applied (reasoning_effort=%s) ===" % a.effort)
        print("starts with:", repr(prompt[:200]))
        print("ends with:  ", repr(prompt[-250:]))
    except Exception as e:  # noqa: BLE001
        print("\n/apply-template failed:", repr(e)[:300])

    if prompt:
        try:
            r = call(base, "/completion", {"prompt": prompt, "n_predict": 8, "temperature": 0, "n_probs": 10,
                                           "cache_prompt": False})
            show("/completion raw reply (n_predict 8, n_probs 10)", r)
        except Exception as e:  # noqa: BLE001
            print("\n/completion failed:", repr(e)[:300])
    try:
        r = call(base, "/v1/chat/completions", {"messages": msgs, "max_tokens": 8, "temperature": 0, "logprobs": True,
                                                "top_logprobs": 10, "chat_template_kwargs": kw})
        show("/v1/chat/completions raw reply (max_tokens 8, top_logprobs 10)", r)
    except Exception as e:  # noqa: BLE001
        print("\n/v1/chat/completions failed:", repr(e)[:300])
    for lab in P.LABELS.values():
        try:
            show(f"/tokenize {lab!r}", call(base, "/tokenize", {"content": lab, "add_special": False}), 300)
        except Exception as e:  # noqa: BLE001
            print("/tokenize failed:", repr(e)[:200])


if __name__ == "__main__":
    main()
