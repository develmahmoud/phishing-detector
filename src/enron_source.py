#!/usr/bin/env python3
"""Build the new legitimate human pool (Source A legitimate) from the CMU Enron corpus (May 7, 2015 version).

Why: the human audit of rewritten SpamAssassin mailing-list mail failed (deviation 33). The supervisor approved
the Enron corpus, restricted to standalone messages, as the legitimate human source.

Reads the archive directly (no unpacking; it holds about 520,000 files):

  python src/enron_source.py --archive E:\\phishing-study\\data_raw\\enron_mail_20150507.tar.gz

Needs PHISHING_ROOT (project folder with data_clean/ and protocol/). Writes
  data_clean/enron_pool.csv            text, y (=0), user, year, folder, enron_id   (stays off GitHub)
  protocol/data_provenance_enron.csv   emails left after each rule
  protocol/enron_report.txt            counts, lengths, years, share with [URL]

Selection rules (all fixed here, seed 42):
  1. only the author's own sent folders (sent, sent_items, _sent_mail), so every message is written by one person;
  2. standalone: drop subjects starting Re:/Fw:/Fwd:, any quoted text (lines starting with ">", "-----Original Message-----",
     "wrote:", "Forwarded by"), and automatic mail (calendar, "automatically generated", "out of office");
  3. drop messages sent to more than 15 recipients (mass mail);
  4. the cleaning rules of extend_source_b.py, unchanged (masking, 50 to 3,000 characters, embedded headers, readable
     text, English, exact duplicates), applied in the same order;
  5. at most --cap emails per mailbox (default 200), chosen at random with seed 42, so no person dominates.
Nothing here is run on a detector and nothing is rewritten.
"""
import argparse
import email
import os
import re
import sys
import tarfile
from email import policy

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extend_source_b as eb  # the cleaning rules (mask, readable, is_english, EMBEDDED, LEAK) live there

ROOT = os.environ.get("PHISHING_ROOT", ".")
CLEAN = os.path.join(ROOT, "data_clean")
PROT = os.path.join(ROOT, "protocol")
SEED = 42
SENT = {"sent", "sent_items", "_sent_mail"}
LOG = eb.LOG

SUBJECT_REPLY = re.compile(r"(?i)^\s*(?:re|fw|fwd)\s*:")
QUOTED = re.compile(r"(?im)(?:^\s*>)|(?:-{2,}\s*original message\s*-{2,})|(?:\bwrote:)|(?:forwarded by)|(?:^\s*from:.*\n\s*(?:sent|to|date):)")
AUTO = re.compile(r"(?i)automatically generated|auto-?reply|out of (?:the )?office|calendar entry|meeting request|this is an automated|do not reply to this")


def parse(raw):
    """Return (subject, n_recipients, year, body) or None."""
    msg = email.message_from_bytes(raw, policy=policy.compat32)
    body = None
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                body = part.get_payload(decode=True)
                break
    elif msg.get_content_type() == "text/plain":
        body = msg.get_payload(decode=True)
    if body is None:
        return None
    body = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else str(body)
    rcpt = 0
    for h in ("To", "Cc", "Bcc"):
        v = msg.get(h) or ""
        rcpt += len([x for x in re.split(r"[,;]", str(v)) if "@" in x])
    m = re.search(r"\b(19|20)\d\d\b", str(msg.get("Date") or ""))
    return str(msg.get("Subject") or ""), rcpt, int(m.group()) if m else None, body


def read_archive(path):
    rows = []
    seen = 0
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.replace("\\", "/").split("/")
            # maildir/<user>/<folder>/.../<file>
            if len(parts) < 4 or parts[0] != "maildir" or parts[2].lower() not in SENT:
                continue
            seen += 1
            raw = tf.extractfile(m).read()
            try:
                p = parse(raw)
            except Exception:
                p = None
            if p is None:
                continue
            subj, rcpt, year, body = p
            rows.append({"enron_id": m.name, "user": parts[1], "folder": parts[2].lower(), "subject": subj,
                         "n_rcpt": rcpt, "year": year, "body": body})
    return pd.DataFrame(rows), seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--cap", type=int, default=200, help="at most this many emails per mailbox")
    ap.add_argument("--out", default=os.path.join(CLEAN, "enron_pool.csv"))
    a = ap.parse_args()
    os.makedirs(CLEAN, exist_ok=True)
    os.makedirs(PROT, exist_ok=True)

    df, seen = read_archive(a.archive)
    LOG.append({"collection": "enron", "rule": f"files in sent folders ({seen}); of these with a plain-text body", "emails_left": len(df)})

    def step(rule, d, keep):
        d = d[keep]
        LOG.append({"collection": "enron", "rule": rule, "emails_left": len(d)})
        return d

    d = df
    d = step("drop replies and forwards by subject (Re:, Fw:, Fwd:)", d, ~d.subject.str.contains(SUBJECT_REPLY))
    d = step("drop messages with quoted text or forwarded blocks", d, ~d.body.str.contains(QUOTED))
    d = step("drop automatic mail", d, ~(d.subject + " " + d.body).str.contains(AUTO))
    d = step("drop messages to more than 15 recipients", d, d.n_rcpt <= 15)
    d = d.reset_index(drop=True)
    d = eb.clean(d, "enron", text_col="body")  # same masking and cleaning rules as Sources A and B (adds its own log rows)
    d = d.sample(frac=1, random_state=SEED).reset_index(drop=True)
    before = len(d)
    d = d.groupby("user", group_keys=False).head(a.cap).reset_index(drop=True)
    LOG.append({"collection": "enron", "rule": f"cap of {a.cap} emails per mailbox (seed {SEED})", "emails_left": len(d)})
    d["y"] = 0
    out = d[["text", "y", "user", "year", "folder", "enron_id"]]
    out.to_csv(a.out, index=False)
    pd.DataFrame(LOG).to_csv(os.path.join(PROT, "data_provenance_enron.csv"), index=False)

    share_url = out.text.str.contains("[URL]", regex=False).mean()
    share_mail = out.text.str.contains("[EMAIL_ADDRESS]", regex=False).mean()
    rep = ["Enron legitimate pool (CMU May 7, 2015 version)", f"archive: {os.path.basename(a.archive)}", ""]
    rep += [f"{r['rule']}: {r['emails_left']}" for r in LOG]
    rep += ["", f"before cap: {before}; after cap: {len(out)}; mailboxes: {out.user.nunique()}",
            f"median characters: {int(out.text.str.len().median())}",
            f"share with [URL]: {share_url:.3f}",
            f"share with [EMAIL_ADDRESS]: {share_mail:.3f}",
            "years: " + str(out.year.value_counts().sort_index().to_dict()),
            "per mailbox (top 5): " + str(out.user.value_counts().head(5).to_dict())]
    open(os.path.join(PROT, "enron_report.txt"), "w", encoding="utf-8").write("\n".join(rep))
    print("\n".join(rep))
    print("\nwritten:", a.out)


if __name__ == "__main__":
    main()
