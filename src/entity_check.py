"""Cheap automatic check that a rewrite kept the names, numbers and placeholders.

No model, no GPU. Flags: names or numbers dropped or added, sender/addressee swapped,
currency added. A flagged rewrite is not used (or is retried). Passing this check does
not prove the meaning is kept: the human audit still decides.

CLI test on a scored audit sheet:
  python src/entity_check.py eval <sheet.xlsx>   (columns: Pair, Class, Original, Rewrite, Score)
"""
import re
import sys

NUMWORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
            "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12"}
SKIP = {"I", "The", "A", "An", "In", "On", "At", "It", "We", "You", "He", "She", "They", "This",
        "That", "These", "Those", "If", "As", "And", "But", "So", "Or", "For", "To", "Of", "My",
        "Our", "Your", "His", "Her", "Their", "Please", "Thanks", "Thank", "Regards", "Best",
        "Sincerely", "Kind", "Kindly", "Dear", "Hi", "Hello", "Hey", "Let", "Also", "However",
        "Additionally", "Furthermore", "Given", "Once", "Specifically", "Attached", "Enclosed",
        "Here", "There", "When", "What", "Who", "Why", "How", "Could", "Can", "Would", "Should",
        "Will", "Do", "Does", "Did", "Is", "Are", "Was", "Were", "Be", "Not", "No", "Yes", "OK",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December", "Date", "Time", "Location", "Place", "Subject", "Note",
        "FYI", "Re", "Fw", "Fwd", "Looking", "Following", "Upon", "Regarding", "Given", "Due",
        "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec", "Mgr",
        "Part", "Paragraph", "Schedule", "Section", "Not", "Just", "Now", "Then", "Therefore"}
CLOSERS = {"regards", "best", "thanks", "thank", "sincerely", "kind", "cheers"}


def _norm_numbers(t):
    t = re.sub(r"(?<=\d),\s?(?=\d{3}\b)", "", t)            # 1, 147 -> 1147
    t = re.sub(r"(?:(?<=\s)|^)\d{1,2}[.)](?=\s)", " ", t)       # list markers 1. 2) are not numbers
    out = set(re.findall(r"\d+(?:\.\d+)?", t))
    for w in re.findall(r"[A-Za-z]+", t.lower()):
        if w in NUMWORDS:
            out.add(NUMWORDS[w])
    out = {o.rstrip("0").rstrip(".") if "." in o else o for o in out}
    return out


def _currency(t):
    return set(re.findall(r"[$€£¥]", t))


def _placeholders(t):
    return re.findall(r"\[(?:URL|EMAIL_ADDRESS|PHONE_NUMBER)\]", t)


PLACEHOLDER = re.compile(r"\[(?:URL|EMAIL_ADDRESS|PHONE_NUMBER)\]")


def _words(t):
    t = PLACEHOLDER.sub(" ", t)
    return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]*", t)}


def _names(t):
    """Capitalised words in the middle of a sentence, plus short all-caps acronyms."""
    names = set()
    t = PLACEHOLDER.sub(" ", t)
    toks = re.findall(r"[A-Za-z][A-Za-z'&\-]*|[.!?:]|\n", t)
    start = True
    for w in toks:
        if w in ".!?:\n":
            start = True
            continue
        if "'" in w:
            start = False
            continue
        if re.fullmatch(r"[A-Z]{2,5}", w) and w not in SKIP:
            names.add(w)
        elif w[0].isupper() and not w.isupper() and not start and w not in SKIP and len(w) > 1:
            names.add(w)
        start = False
    return names


def _edge_names(t):
    """Names in the greeting (before the first , : - ) and in the sign-off (last 3 words)."""
    greet, sign = set(), set()
    m = re.match(r"\s*(?:(?:dear|hi|hello|hey)\s+)?([A-Z][A-Za-z'\-]+(?:\s*[/&]\s*[A-Z][A-Za-z'\-]+|\s+and\s+[A-Z][A-Za-z'\-]+)?)\s*[,:\-]", t)
    if m:
        greet = {w for w in re.findall(r"[A-Z][A-Za-z'\-]+", m.group(1)) if w not in SKIP}
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", t)
    tail = [w for w in words[-3:] if w[0].isupper() and w.lower() not in CLOSERS and w not in SKIP]
    if tail:
        sign = {tail[-1]}
    return greet, sign


def _same(a, b):
    a, b = a.lower(), b.lower()
    return a == b or a.startswith(b) or b.startswith(a)


def _missing(src, dst):
    return {s for s in src if not any(_same(s, d) for d in dst)}


def check_entities(orig, rew):
    """Return a list of flag strings; empty list = passes."""
    flags = []
    on, rn = _names(orig), _names(rew)
    ow, rw = _words(orig), _words(rew)
    miss = {n for n in on if not any(_same(n, w) for w in rw)}
    add = {n for n in rn if not any(_same(n, w) for w in ow)}
    if miss:
        flags.append("dropped name/acronym: " + ", ".join(sorted(miss)))
    if add:
        flags.append("added name/acronym: " + ", ".join(sorted(add)))
    nm, na = _norm_numbers(orig), _norm_numbers(rew)
    if nm - na:
        flags.append("dropped number: " + ", ".join(sorted(nm - na)))
    if na - nm:
        flags.append("added number: " + ", ".join(sorted(na - nm)))
    if _currency(rew) - _currency(orig):
        flags.append("added currency")
    if sorted(_placeholders(orig)) != sorted(_placeholders(rew)):
        flags.append("placeholder count changed")
    og, os_ = _edge_names(orig)
    rg, rs = _edge_names(rew)
    if og and {n for n in og if not any(_same(n, w) for w in rw)}:
        flags.append("greeting name dropped: " + ", ".join(sorted({n for n in og if not any(_same(n, w) for w in rw)})))
    if og and rg and not any(_same(x, y) for x in og for y in rg):
        flags.append("addressee changed")
    if os_ and rs and not any(_same(x, y) for x in os_ for y in rs):
        flags.append("sign-off changed")
    return flags + check_v6(orig, rew)


NUM_CUR = re.compile(r"([$£€]?)\s?(\d[\d,]*(?:\.\d+)?)")


def _cur_by_number(t):
    out = {}
    for cur, num in NUM_CUR.findall(t):
        out.setdefault(num.replace(",", "").rstrip("."), set()).add(bool(cur))
    return out


def check_v6(orig, rew):
    """Rule v6 (general rules found in the Phi-4 trials of 2026-12-23): a question stays a question, no markdown is
    added, and a currency sign is not attached to (or removed from) a number that had none (or had one)."""
    flags = []
    if orig.count("?") > rew.count("?"):
        flags.append("question mark lost")
    md = re.compile(r"\*\*[^*]+\*\*|__[^_]+__")
    if md.search(rew) and not md.search(orig):
        flags.append("markdown added")
    co, cr = _cur_by_number(orig), _cur_by_number(rew)
    for n in set(co) & set(cr):
        if co[n] == {False} and True in cr[n]:
            flags.append(f"currency added to {n}")
        if co[n] == {True} and cr[n] == {False}:
            flags.append(f"currency dropped from {n}")
    return flags


def _eval(path):
    import openpyxl
    from collections import Counter
    ws = openpyxl.load_workbook(path)["Pairs"]
    res = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        f = check_entities(r[2], r[3])
        res.append((r[0], r[4], f))
        print(f"#{r[0]:>2} score={r[4]} {'FLAG' if f else 'ok  '} {'; '.join(f)}")
    tab = Counter((s, bool(f)) for _, s, f in res)
    print()
    for s in (0, 1, 2):
        n = tab[(s, True)] + tab[(s, False)]
        print(f"score {s}: {n} pairs, flagged {tab[(s, True)]}, passed {tab[(s, False)]}")
    p = [s for _, s, f in res if not f]
    print(f"\nAfter the filter: {len(p)} pairs remain, of which {sum(1 for s in p if s == 2)} preserved "
          f"({100 * sum(1 for s in p if s == 2) / max(1, len(p)):.0f}%)")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "eval":
        _eval(sys.argv[2])
    else:
        print(__doc__)
