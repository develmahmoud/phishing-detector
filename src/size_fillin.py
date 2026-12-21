#!/usr/bin/env python3
"""Read-only sizing: how many Source C rewrites fail ONLY because of added bracketed text, and how many of
those add only simple fill-in fields such as [Your Address] (which a strip rule could remove).

  python src/size_fillin.py            # needs PHISHING_ROOT; reads outputs/rewrites_all_checked_v2.csv
Writes nothing except outputs/fillin_examples.txt (30 examples per kind, for reading).
"""
import os
import re
import sys
import pandas as pd

ROOT = os.environ.get("PHISHING_ROOT", ".")
BR = re.compile(r"\[[^\[\]]{3,}\]")
FILL = re.compile(r"^\[(your|company|recipient|sender|name|date|insert|contact|phone|address|position|title|city|website|email|full|mailing|job|organization|bank)\b", re.I)
SKIP = {"[url]", "[email_address]", "[phone_number]"}


def added(orig, rew):
    have = {b.lower() for b in BR.findall(str(orig))}
    return [b for b in BR.findall(str(rew)) if b.lower() not in SKIP and b.lower() not in have]


def main():
    f = os.path.join(ROOT, "outputs", "rewrites_all_checked_v2.csv")
    d = pd.read_csv(f)
    d["flags"] = d["flags"].fillna("")
    d["add"] = [added(o, r) for o, r in zip(d["text"], d["text_c"])]
    has = d["add"].map(len) > 0
    only = d["flags"] == "bracket added"
    fill = d["add"].map(lambda l: len(l) > 0 and all(FILL.match(x) for x in l))
    print(f"rewrites {len(d)} | with any added bracket {int(has.sum())} {d[has].groupby('y').size().to_dict()}")
    print("pass all rules now:", d[d['ok']].groupby('y').size().to_dict() if "ok" in d else "n/a")
    print("fail ONLY because of added brackets:", d[only].groupby("y").size().to_dict())
    print("   of which only simple fill-in fields:", d[only & fill].groupby("y").size().to_dict())
    print("   of which other brackets (notes, omissions):", d[only & ~fill].groupby("y").size().to_dict())
    fail_other = d[has & ~only]
    print("with added brackets AND another failure (not recoverable):", fail_other.groupby("y").size().to_dict())
    print("if simple fill-in fields were stripped, pairs passing would be:",
          (d[d['ok']].groupby('y').size() + d[only & fill].groupby('y').size()).to_dict())
    out = os.path.join(ROOT, "outputs", "fillin_examples.txt")
    with open(out, "w", encoding="utf-8") as g:
        for name, m in (("FILL-IN ONLY", only & fill), ("OTHER BRACKETS", only & ~fill)):
            g.write(f"=== {name} ===\n")
            for _, r in d[m].sample(min(30, int(m.sum())), random_state=1).iterrows():
                g.write(f"{r['base_id']} y={r['y']}: {r['add']}\n")
    print("examples:", out)


if __name__ == "__main__":
    main()
