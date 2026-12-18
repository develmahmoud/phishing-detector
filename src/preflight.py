#!/usr/bin/env python3
"""Cheap check before a big model download: loads only the config and tokenizer (a few MB).

  python src/preflight.py --model mistral_small_32

Reports which loader class accepts the model, whether the chat template builds, how the two labels
tokenize (they must have the same length), and the end of a rendered prompt. Does not download weights.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as P  # noqa: E402
import pilot_detector as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fallback", action="store_true")
    a = ap.parse_args()
    specs = json.load(open(os.path.join(HERE, "models.json")))
    spec = specs[a.model]
    mid = spec.get("fallback_id") if a.fallback and spec.get("fallback_id") else spec["id"]
    print("model:", mid)

    from transformers import AutoConfig
    from transformers.models.auto import modeling_auto as M
    cfg = AutoConfig.from_pretrained(mid, revision=spec.get("revision"))
    mt = cfg.model_type
    causal = mt in M.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    vl = mt in getattr(M, "MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES", {})
    print(f"model_type: {mt} | text-only loader accepts: {causal} | image-text loader accepts: {vl}")
    if not (causal or vl):
        print("PROBLEM: neither loader accepts this model type. Update transformers or change the loader.")

    tok = D.load_tokenizer(mid, spec.get("revision"), spec)
    try:
        render, source = D.make_renderer(tok, mid, spec.get("revision"))
        s = render(P.build("P1", "Example email text with a [URL] link."))
    except Exception as e:  # noqa: BLE001
        print("PROBLEM: chat template failed:", repr(e)[:300])
        return
    print(f"chat template ok (from the {source}); the prompt starts with {s[:80]!r}")
    print("and ends with", repr(s[-120:]))
    ids = {k: tok(v, add_special_tokens=False).input_ids for k, v in P.LABELS.items()}
    for k, v in ids.items():
        print(f"label {P.LABELS[k]}: {len(v)} tokens {v} -> {[tok.decode([t]) for t in v]}")
    print("label lengths equal:", len(ids["phish"]) == len(ids["legit"]))
    if ids["phish"][0] == ids["legit"][0]:
        print("NOTE: both labels start with the same token.")


if __name__ == "__main__":
    main()
