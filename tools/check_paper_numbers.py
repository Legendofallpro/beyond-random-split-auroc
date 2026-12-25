"""Trace every number in the paper drafts back to the sources that section names.

Each draft is split into sections (markdown headings). For every decimal number (0.668, 3.18) and percentage (76%)
in a section, the same value must appear in one of the files that section itself cites: paths in `backticks` or in
HTML comments, within that section or in the file header. The unified results table is always allowed. Cited JSON
text files (reports, audits, preregistrations, tables) are indexed by the numbers they contain. Cited JSON files are
ignored unless --json is given or the JSON is cited on the same line as the number, because a large result JSON contains thousands of values and matches almost any
number. Plain integers are not checked.

Known limit: a number swapped for another value quoted in the same sources (e.g. 0.664 for 0.646, both in the
unified table) still passes. The check catches typos and numbers with no source, not every mix-up.

Scoping to cited sources is what gives the check teeth: indexed globally, almost every two-decimal number exists
somewhere. A traced number is traceable, not necessarily correct in context; untraced numbers must be fixed or
given a source. Exit code 1 if anything is untraced.

    .venv/bin/python -I tools/check_paper_numbers.py            # all drafts
    .venv/bin/python -I tools/check_paper_numbers.py FILE.md    # one file
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUM = re.compile(r"(?<![\w.])[−\-+]?(\d+\.\d+|\d+(?=\s?%))(\s?%)?")
ALWAYS = ["results/paper/unified_table.md"]
USE_JSON = "--json" in sys.argv   # off by default: big result JSONs contain thousands of values and match almost anything
PATH = re.compile(r"(?:results|research|physics|tools|independent_review|next_stage|engineering_gate|paper/refs)/[\w./*-]+")
_cache = {}


def norm(tok):
    """'0.680' -> '0.68'; '76 %' -> '76%'."""
    tok = tok.replace(" ", "")
    pct = tok.endswith("%")
    core = tok.rstrip("%")
    if "." in core:
        core = core.rstrip("0").rstrip(".") or "0"
    return core + ("%" if pct else "")


def values_of(rel):
    """Numbers in one cited file (globs allowed; a cited directory means its .json and .md files)."""
    if rel in _cache:
        return _cache[rel]
    vals = set()
    rel = rel.rstrip(".,;:)")
    hits = sorted(ROOT.glob(rel)) if "*" in rel else [ROOT / rel]
    files = []
    for h in hits:
        if h.is_dir():
            files += sorted(h.glob("*.json")) + sorted(h.glob("*.md"))
        elif h.exists():
            files.append(h)
    for f in files:
        if f.suffix == ".json":
            if not USE_JSON:
                continue
            try:
                walk(json.loads(f.read_text()), vals)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
        elif f.suffix in (".md", ".csv", ".txt", ".py"):
            for m in NUM.finditer(f.read_text(errors="ignore")):
                t = norm(m.group(1) + (m.group(2) or ""))
                vals.add(t)
                vals.add(t.rstrip("%"))
                core = t.rstrip("%")
                if "." in core and len(core.split(".")[1]) > 2:      # 0.668 may be quoted as 0.67 (never to 1 decimal)
                    for n in (2, 3):
                        vals.add(norm(f"{float(core):.{n}f}"))
    _cache[rel] = vals
    return vals


def walk(o, vals):
    if isinstance(o, dict):
        for v in o.values():
            walk(v, vals)
    elif isinstance(o, list):
        for v in o:
            walk(v, vals)
    elif isinstance(o, float) or (isinstance(o, int) and not isinstance(o, bool)):
        a = abs(float(o))
        for n in (1, 2, 3, 4):
            vals.add(norm(f"{a:.{n}f}"))
        if a <= 1.0:
            for n in (0, 1):
                vals.add(norm(f"{a * 100:.{n}f}") + "%")
                vals.add(norm(f"{a * 100:.{n}f}"))


def sections(text):
    """Split into (start_line, lines) at markdown headings; the part before the first heading is the header."""
    out, cur, start = [], [], 1
    for i, line in enumerate(text.splitlines(), 1):
        if line.startswith("#") and cur:
            out.append((start, cur))
            cur, start = [], i
        cur.append(line)
    out.append((start, cur))
    return out


def check(path):
    secs = sections(path.read_text())
    header_paths = set(PATH.findall("\n".join(secs[0][1])))
    misses, unsourced = [], []
    global USE_JSON
    for start, lines in secs:
        raw = "\n".join(lines)
        cited = set(PATH.findall(raw)) | header_paths
        vals = set()
        for rel in ALWAYS + sorted(cited):
            vals |= values_of(rel)
        body = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"), raw, flags=re.S)
        for j, line in enumerate(body.splitlines()):
            line_vals = set()
            line_json = [r for r in PATH.findall(line) if r.rstrip(".,;:)").endswith(".json")]
            if line_json:          # a JSON cited on the same line is indexed for that line only
                saved, USE_JSON = USE_JSON, True
                for r in line_json:
                    _cache.pop(r, None)
                    line_vals |= values_of(r)
                    _cache.pop(r, None)
                USE_JSON = saved
            for m in NUM.finditer(line):
                t = norm(m.group(1) + (m.group(2) or ""))
                if t not in vals and t.rstrip("%") not in vals and t not in line_vals and t.rstrip("%") not in line_vals:
                    misses.append((start + j, m.group(0).strip(), line.strip()[:100]))
        if not cited and NUM.search(body):
            unsourced.append(start)
    return misses, unsourced


def main():
    targets = [Path(a).resolve() for a in sys.argv[1:] if a != "--json"] or sorted((ROOT / "paper/draft").glob("*.md")) + [ROOT / "paper/figures/CAPTIONS.md"]
    total = 0
    for t in targets:
        misses, unsourced = check(t)
        total += len(misses)
        print(f"{t.relative_to(ROOT)}: {len(misses)} untraced" + (f"; sections citing no source start at lines {unsourced}" if unsourced else ""))
        for ln, tok, ctx in misses:
            print(f"  L{ln}: {tok:>8}   {ctx}")
    print(f"\n{total} untraced number(s) across {len(targets)} file(s)")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
