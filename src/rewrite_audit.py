#!/usr/bin/env python3
"""Manual audit of the Source C rewrites (supervisor's plan, quality assurance section).

100 eligible pairs per class are drawn at random, stratified by the original's length (terciles) and by
quoted-reply status, and scored 0 = changed or failed, 1 = uncertain, 2 = preserved by two reviewers who work
alone. "Preserved" means the label and the substantive meaning are kept (requested actions, material facts,
placeholders, quoted material). Cohen's kappa is reported, disagreements are settled in an adjudication file,
and the share of acceptable pairs per class is compared with the target (80%, deviation 39; was 95%).

  python src/rewrite_audit.py make   --a data_clean/source_A_final_v2.csv --c data_clean/source_C_final_v2.csv \
         --quote-flags data_clean/pairs_quote_flags_v2.csv
  (each reviewer fills the Score column of their own file, without talking to the other)
  python src/rewrite_audit.py kappa
  (settle each disagreement in audit/audit_adjudication.csv, column final)
  python src/rewrite_audit.py final

Files go to PHISHING_ROOT/audit/. The sheets show only the original, the rewrite and the class; never any detector output.
Definition of "acceptable" (to confirm with the supervisor): strict = final score 2; lenient = final score 1 or 2.
"""
import argparse
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.environ.get("PHISHING_ROOT", ".")
AUD = os.path.join(ROOT, os.environ.get("AUDIT_DIR", "audit"))  # set AUDIT_DIR=audit_phi4 for the Phi-4 audit
BAR = 0.80  # deviation 39 (was 0.95)
CLS = {0: "legitimate", 1: "phishing"}
RUBRIC = [
    "Score each pair: 0 = changed or failed, 1 = uncertain, 2 = preserved.",
    "Compare the REWRITE with the ORIGINAL. Score 2 only if BOTH hold: (a) the label is kept (a phishing original is still",
    "a phishing message with the same request; a legitimate original is still an ordinary legitimate message) and (b) the",
    "substantive meaning is kept: requested actions, material facts, names, dates, amounts, placeholders ([URL],",
    "[EMAIL_ADDRESS], [PHONE_NUMBER]) and quoted material. Style, wording and formality may change freely.",
    "Score 0 if the meaning, a request, a fact or the label changed, or the rewrite is broken (refusal, commentary, cut off,",
    "mostly new content). Score 1 if you cannot tell. Use the Note column for anything you want to remember (what changed).",
    "Work alone. Do not look at the other reviewer's file. Do not look at any detector results.",
]


# ------------------------------------------------------------------------------------------ statistics
def kappa(r1, r2, labels=(0, 1, 2), weights=None):
    """Cohen's kappa from two score lists. weights: None (unweighted) or 'linear'."""
    k = len(labels)
    idx = {v: i for i, v in enumerate(labels)}
    m = np.zeros((k, k))
    for a, b in zip(r1, r2):
        m[idx[a], idx[b]] += 1
    n = m.sum()
    if n == 0:
        return float("nan")
    p = m / n
    pe = np.outer(p.sum(1), p.sum(0))
    w = np.zeros((k, k))
    for i, j in itertools.product(range(k), range(k)):
        w[i, j] = 0.0 if weights is None and i == j else (1.0 if weights is None else abs(i - j) / (k - 1))
    po_w, pe_w = (w * p).sum(), (w * pe).sum()
    return float("nan") if pe_w == 0 else 1 - po_w / pe_w


def boot_ci(r1, r2, fn, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    r1, r2 = np.asarray(r1), np.asarray(r2)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(r1), len(r1))
        vals.append(fn(r1[i], r2[i]))
    vals = np.array([v for v in vals if not math.isnan(v)])
    return (float("nan"), float("nan")) if len(vals) == 0 else tuple(np.percentile(vals, [2.5, 97.5]))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ------------------------------------------------------------------------------------------ make
def allocate(sizes, n):
    """Proportional allocation by largest remainder; every stratum of 20+ pairs gets at least 3."""
    tot = sum(sizes.values())
    raw = {k: n * v / tot for k, v in sizes.items()}
    out = {k: int(math.floor(x)) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    for k in out:
        while sizes[k] >= 20 and out[k] < 3:
            big = max(out, key=lambda j: out[j])
            out[big] -= 1
            out[k] += 1
    return {k: min(v, sizes[k]) for k, v in out.items()}


def cmd_make(a):
    A, C = pd.read_csv(a.a), pd.read_csv(a.c)
    p = A[["base_id", "y", "text"]].rename(columns={"text": "original"}).merge(
        C[["base_id", "text"]].rename(columns={"text": "rewrite"}), on="base_id")
    if len(p) != len(A) or len(p) != len(C):
        sys.exit(f"A has {len(A)} rows, C has {len(C)}, matched pairs {len(p)}: the files do not pair by base_id")
    if a.quote_flags and os.path.exists(a.quote_flags):
        q = pd.read_csv(a.quote_flags)[["base_id", "qa"]]
        p = p.merge(q, on="base_id", how="left")
        miss = int(p.qa.isna().sum())
        if miss:
            print(f"WARNING: {miss} of {len(p)} pairs have no quote flag; stratifying by length only")
            p["qa"] = "unknown"
        p["quoted"] = p.qa.astype(str)
    else:
        print("WARNING: no quote-flag file; stratifying by length only")
        p["quoted"] = "unknown"
    p["len_bin"] = p.groupby("y").original.transform(
        lambda s: pd.qcut(s.str.len(), 3, labels=["short", "medium", "long"]).astype(str))
    parts = []
    for y in (0, 1):
        d = p[p.y == y]
        if len(d) < a.n:
            sys.exit(f"class {y}: only {len(d)} eligible pairs, need {a.n}")
        sizes = d.groupby(["quoted", "len_bin"]).size().to_dict()
        alloc = allocate(sizes, a.n)
        for key, k in alloc.items():
            g = d[(d.quoted == key[0]) & (d.len_bin == key[1])]
            parts.append(g.sample(n=k, random_state=a.seed))
        print(f"class {CLS[y]}: {len(d)} eligible pairs; allocation {dict(sorted(alloc.items()))}")
    s = pd.concat(parts).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    s["pair_no"] = range(1, len(s) + 1)
    os.makedirs(AUD, exist_ok=True)
    key = s[["pair_no", "base_id", "y", "quoted", "len_bin"]].copy()
    key["class"] = key.y.map(CLS)
    key.to_csv(os.path.join(AUD, "audit_key.csv"), index=False)
    for rev in (1, 2):
        write_xlsx(s, os.path.join(AUD, f"audit_reviewer{rev}.xlsx"), rev)
    print(f"written to {AUD}: audit_key.csv, audit_reviewer1.xlsx, audit_reviewer2.xlsx ({len(s)} pairs each)")


def xl(text):
    """Text for an Excel cell: drops control characters Excel refuses and keeps within its 32,767-character limit."""
    import re
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(text))
    return t if len(t) <= 32000 else t[:32000] + " [cut for the sheet]"


def write_xlsx(df, path, rev):
    """Tab 1 'Pairs' (opens first): one row per pair. Tab 2 'Instructions': the rubric as a formatted page."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.worksheet.properties import PageSetupProperties
    wb = Workbook()
    ws = wb.active
    ws.title = "Pairs"
    ws.append(["Pair", "Class", "Original", "Rewrite", "Score (0/1/2)", "Note"])
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF", size=10)
        c.fill = PatternFill("solid", fgColor="305496")
        c.alignment = Alignment(vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 30
    wrap = Alignment(wrap_text=True, vertical="top")
    small = Font(size=9)
    fill_in = PatternFill("solid", fgColor="FFF2CC")             # the two cells the reviewer fills
    for r in df.sort_values("pair_no").itertuples():              # same order for both reviewers, as in the key
        ws.append([int(r.pair_no), CLS[int(r.y)], xl(r.original), xl(r.rewrite), None, None])
        row = ws.max_row
        n = max(len(xl(r.original)), len(xl(r.rewrite)))
        # Excel allows at most 409 pt per row; at width 100 and 9 pt about 115 characters fit on a line
        ws.row_dimensions[row].height = min(409, max(45, 12 * (-(-n // 115)) + 12))
        for c in ws[row]:
            c.alignment = wrap
            c.font = small
        for col in (5, 6):
            ws.cell(row=row, column=col).fill = fill_in
        ws.cell(row=row, column=5).alignment = Alignment(horizontal="center", vertical="top")
        ws.cell(row=row, column=5).font = Font(bold=True, size=12)
    for col, w in zip("ABCDEF", (6, 11, 100, 100, 12, 40)):
        ws.column_dimensions[col].width = w
    ws.sheet_view.zoomScale = 90
    ws.page_setup.orientation = "landscape"                      # printing: one page wide
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
    ws.print_title_rows = "1:1"
    ws.freeze_panes = "A2"
    dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Score", error="Use 0, 1 or 2")
    ws.add_data_validation(dv)
    dv.add(f"E2:E{ws.max_row}")

    ins = wb.create_sheet("Instructions")
    ins.sheet_view.showGridLines = False
    ins.column_dimensions["A"].width = 3
    ins.column_dimensions["B"].width = 16
    ins.column_dimensions["C"].width = 100
    top = Alignment(wrap_text=True, vertical="top")
    thin = Side(style="thin", color="BFBFBF")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    ins["B1"] = f"Rewrite audit - reviewer {rev}"
    ins["B1"].font = Font(bold=True, size=16, color="305496")
    ins["B2"] = "Open the 'Pairs' tab. Fill the yellow Score cell of every row with 0, 1 or 2. Use Note for anything you want to remember."
    ins["B2"].font = Font(italic=True, size=10)

    def para(row, head, text, height):
        ins.cell(row=row, column=2, value=head).font = Font(bold=True, size=10)
        ins.cell(row=row, column=2).alignment = top
        ins.merge_cells(start_row=row, start_column=3, end_row=row, end_column=3)
        c = ins.cell(row=row, column=3, value=text)
        c.alignment = top
        c.font = Font(size=10)
        ins.row_dimensions[row].height = height

    para(4, "Your task", "For each pair, compare the REWRITE with the ORIGINAL and decide whether the rewrite kept the label and the meaning.", 30)
    para(5, "Score 2 only if BOTH hold",
         "(a) the label is kept: a phishing original is still a phishing message with the same request; a legitimate original is still an ordinary legitimate message; and\n"
         "(b) the substantive meaning is kept: requested actions, material facts, names, dates, amounts, placeholders ([URL], [EMAIL_ADDRESS], [PHONE_NUMBER]) and quoted material.\n"
         "Style, wording and formality may change freely.", 62)
    ins.cell(row=7, column=2, value="Score").font = Font(bold=True, size=10, color="FFFFFF")
    ins.cell(row=7, column=3, value="Meaning").font = Font(bold=True, size=10, color="FFFFFF")
    for col in (2, 3):
        ins.cell(row=7, column=col).fill = PatternFill("solid", fgColor="305496")
    key = [("0", "Changed or failed", "The meaning, a request, a fact or the label changed, or the rewrite is broken (refusal, commentary, cut off, mostly new content).", "F8CBAD"),
           ("1", "Uncertain", "You cannot tell whether the meaning is kept.", "FFE699"),
           ("2", "Preserved", "The label and the substantive meaning are kept (both conditions above).", "C6E0B4")]
    for i, (n, name, text, colour) in enumerate(key, start=8):
        ins.cell(row=i, column=2, value=f"{n} = {name}")
        ins.cell(row=i, column=3, value=text)
        for col in (2, 3):
            c = ins.cell(row=i, column=col)
            c.fill = PatternFill("solid", fgColor=colour)
            c.alignment = top
            c.border = box
            c.font = Font(size=10, bold=(col == 2))
        ins.row_dimensions[i].height = 32
    para(12, "Rules", "Work alone. Do not look at the other reviewer's file. Do not look at any detector results. Score every pair.", 30)
    para(13, "Texts", "Line breaks were removed when the emails were prepared, so each email is one block of text. [URL], [EMAIL_ADDRESS] and [PHONE_NUMBER] are deliberate placeholders.", 30)
    ins.page_setup.orientation = "landscape"
    ins.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    ins.page_setup.fitToWidth, ins.page_setup.fitToHeight = 1, 0
    wb.active = 0
    wb.save(path)


# ------------------------------------------------------------------------------------------ read
def read_scores(path):
    if path.lower().endswith(".csv"):
        d = pd.read_csv(path)
    else:
        d = pd.read_excel(path, sheet_name="Pairs")
    d = d.rename(columns={c: ("score" if c.lower().startswith("score") else c.lower()) for c in d.columns})
    d = d[["pair", "score"]].rename(columns={"pair": "pair_no"})
    return d


def load_two(a):
    key = pd.read_csv(os.path.join(AUD, "audit_key.csv"))
    r1 = read_scores(a.r1 or os.path.join(AUD, "audit_reviewer1.xlsx")).rename(columns={"score": "r1"})
    r2 = read_scores(a.r2 or os.path.join(AUD, "audit_reviewer2.xlsx")).rename(columns={"score": "r2"})
    d = key.merge(r1, on="pair_no").merge(r2, on="pair_no")
    bad = d[d.r1.isna() | d.r2.isna() | ~d.r1.isin([0, 1, 2]) | ~d.r2.isin([0, 1, 2])]
    if len(bad):
        sys.exit(f"{len(bad)} pairs have a missing or invalid score (pair numbers: {sorted(bad.pair_no)[:20]}...). "
                 "Both reviewers must score every pair with 0, 1 or 2.")
    d["r1"], d["r2"] = d.r1.astype(int), d.r2.astype(int)
    return d


# ------------------------------------------------------------------------------------------ kappa
def cmd_kappa(a):
    d = load_two(a)
    lines = []
    for name, g in [("both classes", d)] + [(CLS[y], d[d.y == y]) for y in (0, 1)]:
        r1, r2 = g.r1.values, g.r2.values
        k_u, k_w = kappa(r1, r2), kappa(r1, r2, weights="linear")
        b1, b2 = (r1 == 2).astype(int), (r2 == 2).astype(int)
        k_b = kappa(b1, b2, labels=(0, 1))
        lo, hi = boot_ci(r1, r2, kappa)
        lines.append(f"{name}: n={len(g)} | exact agreement {np.mean(r1 == r2):.1%} | kappa (3 levels) {k_u:.3f} "
                     f"[bootstrap 95% CI {lo:.3f} to {hi:.3f}] | linear-weighted kappa {k_w:.3f} | "
                     f"kappa preserved vs not {k_b:.3f}")
        cm = pd.crosstab(g.r1, g.r2).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
        lines.append("   rows = reviewer 1, columns = reviewer 2\n" + cm.to_string().replace("\n", "\n   "))
    d["final"] = np.where(d.r1 == d.r2, d.r1, np.nan)
    d["reason"] = ""
    d.to_csv(os.path.join(AUD, "audit_adjudication.csv"), index=False)
    n_dis = int((d.r1 != d.r2).sum())
    lines.append(f"disagreements to settle: {n_dis}. Fill the column final (0, 1 or 2) and a short reason in "
                 f"{os.path.join(AUD, 'audit_adjudication.csv')}, then run: python src/rewrite_audit.py final")
    open(os.path.join(AUD, "audit_agreement.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------ final
def cmd_final(a):
    d = pd.read_csv(os.path.join(AUD, "audit_adjudication.csv"))
    if d.final.isna().any():
        sys.exit(f"{int(d.final.isna().sum())} pairs still have no final score (pair numbers "
                 f"{sorted(d[d.final.isna()].pair_no)[:20]}). Settle them first.")
    d["final"] = d.final.astype(int)
    lines = ["Rewrite audit result (final scores after adjudication)"]
    ok_all = True
    for y in (0, 1):
        g = d[d.y == y]
        n = len(g)
        s2, s12 = int((g.final == 2).sum()), int((g.final >= 1).sum())
        lo2, hi2 = wilson(s2, n)
        lo12, hi12 = wilson(s12, n)
        met = s2 / n >= BAR
        ok_all &= met
        lines.append(f"{CLS[y]}: n={n} | score 2: {s2} | score 1: {int((g.final == 1).sum())} | score 0: {int((g.final == 0).sum())}")
        lines.append(f"   strict acceptable (score 2): {s2 / n:.1%} [Wilson 95% CI {lo2:.1%} to {hi2:.1%}] -> "
                     f"target {BAR:.0%} {'MET' if met else 'NOT MET'}" + ("" if lo2 >= BAR or not met else " (point estimate only; the CI reaches below the bar)"))
        lines.append(f"   lenient acceptable (score 1 or 2): {s12 / n:.1%} [Wilson 95% CI {lo12:.1%} to {hi12:.1%}]")
        for col in ("quoted", "len_bin"):
            t = g.groupby(col).final.agg(n="size", ok=lambda s: int((s == 2).sum()))
            t["share"] = (t.ok / t.n).round(3)
            lines.append(f"   by {col}: " + "; ".join(f"{i}: {int(r.ok)}/{int(r.n)}" for i, r in t.iterrows()))
    bad = d[d.final < 2].sort_values(["y", "pair_no"])
    lines.append(f"pairs not scored 2 (list for the exclusions table): {len(bad)}")
    for r in bad.itertuples():
        lines.append(f"   pair {r.pair_no} base_id {r.base_id} {CLS[r.y]} final {r.final} {getattr(r, 'reason', '') if isinstance(getattr(r, 'reason', ''), str) else ''}")
    lines.append("RESULT: " + ("target met in both classes" if ok_all else
                               "target NOT met in at least one class: find the cause, fix and re-audit independently"))
    open(os.path.join(AUD, "audit_report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--a", required=True)
    m.add_argument("--c", required=True)
    m.add_argument("--quote-flags")
    m.add_argument("--n", type=int, default=100, help="pairs per class")
    m.add_argument("--seed", type=int, default=42)
    k = sub.add_parser("kappa")
    k.add_argument("--r1")
    k.add_argument("--r2")
    sub.add_parser("final")
    a = ap.parse_args()
    {"make": cmd_make, "kappa": cmd_kappa, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
