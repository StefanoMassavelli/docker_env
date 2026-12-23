#!/usr/bin/env python3
"""Check that the rearranged technical report still contains every line of the old one.

The user's rule for docs/TECHNICAL_REPORT.md (2026-12-18): the report is rearranged and extended, never
shortened; no existing sentence is deleted. The old report is kept word for word as "Appendix A. Research
log", with every heading demoted by one level (# -> ##, ...). This script checks that mechanically:

1. Coverage (always): every non-empty line of the old report must appear in the new report, at least as
   many times as in the old one. Headings are compared after stripping their leading '#'s, so the
   demotion does not count as a change. Missing lines are printed with their old line number.
2. Verbatim block (when the markers are present): the text between the research-log markers must be the
   old report with only the headings outside code fences demoted by one level.

The old report is read from git, by default at 87eb5e3: its last version before the merge of 2026-12-23 (HEAD is the new
report since then), so the check does not depend on a copy.

Usage (from src/marl-copa/):
    python3 -B scripts/oneoff/check_report_coverage.py [--rev 87eb5e3] [--old FILE] [--new FILE]
Exit status 0 if both checks pass, 1 otherwise.
"""
import argparse
import collections
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # src/marl-copa/
REPORT = "docs/TECHNICAL_REPORT.md"
BEGIN = "<!-- research-log:begin"
END = "<!-- research-log:end"
HEADING = re.compile(r"^#+ ")


def norm(line):
    """A line as compared: trailing newline dropped, heading '#'s stripped."""
    line = line.rstrip("\n")
    if HEADING.match(line):
        line = line.lstrip("#").lstrip(" ")
    return line


def demote(text):
    """The old report with every heading outside a code fence demoted by one level."""
    out, fence = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fence = not fence
        elif not fence and HEADING.match(line):
            line = "#" + line
        out.append(line)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rev", default="87eb5e3", help="git revision of the old report (default 87eb5e3)")
    ap.add_argument("--old", help="read the old report from this file instead of git")
    ap.add_argument("--new", default=str(ROOT / REPORT), help="the new report (default docs/TECHNICAL_REPORT.md)")
    a = ap.parse_args()

    if a.old:
        old = Path(a.old).read_text(encoding="utf-8")
        src = a.old
    else:
        old = subprocess.run(["git", "show", f"{a.rev}:./{REPORT}"], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout
        src = f"git {a.rev}:{REPORT}"
    new = Path(a.new).read_text(encoding="utf-8")
    ok = True

    # 1. coverage, with multiplicity
    have = collections.Counter(norm(l) for l in new.splitlines() if l.strip())
    need = collections.Counter()
    missing = []
    for n, l in enumerate(old.splitlines(), 1):
        if not l.strip():
            continue
        k = norm(l)
        need[k] += 1
        if need[k] > have[k]:
            missing.append((n, l))
    n_old = sum(1 for l in old.splitlines() if l.strip())
    print(f"old report: {src}, {n_old} non-empty lines; new report: {a.new}")
    if missing:
        ok = False
        print(f"MISSING: {len(missing)} line(s) of the old report are not in the new one:")
        for n, l in missing:
            print(f"  old:{n}: {l}")
    else:
        print("coverage: every non-empty line of the old report is in the new one")

    # 2. the verbatim block
    lines = new.splitlines()
    b = [i for i, l in enumerate(lines) if l.startswith(BEGIN)]
    e = [i for i, l in enumerate(lines) if l.startswith(END)]
    if not b and not e:
        print("verbatim block: no research-log markers, not checked")
    elif len(b) != 1 or len(e) != 1 or b[0] > e[0]:
        ok = False
        print(f"verbatim block: expected one begin and one end marker in that order, found {len(b)} / {len(e)}")
    else:
        block = lines[b[0] + 1:e[0]]
        want = demote(old)
        while block and not block[0].strip():
            block = block[1:]
        while block and not block[-1].strip():
            block = block[:-1]
        if block == want:
            print(f"verbatim block: identical to the old report with headings demoted ({len(want)} lines)")
        else:
            ok = False
            for i, (x, y) in enumerate(zip(block, want)):
                if x != y:
                    print(f"verbatim block: first difference at old line {i + 1}:\n  want: {y}\n  have: {x}")
                    break
            else:
                print(f"verbatim block: length differs ({len(block)} lines, want {len(want)})")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
