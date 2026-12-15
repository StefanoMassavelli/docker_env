"""One-off (user 2026-12-15): full rename DyCon v6 -> v4.2 after the paired S5 test (DECISION NOT_WORSE).

v6 (latent jobs) -> "v4.2 latent" (tag tr_A_v42_latent, config dycon42/config/v42_latent.yaml);
v6x / v6xK3 (explicit jobs, 3 rounds) -> "v4.2" (tag tr_A_v42, config dycon42/config/v42.yaml);
package dycon6 -> dycon42, results_v6 -> results_v42, config section v6: -> v42: (the loader keeps a v6: alias).
Text files are rewritten in place (open/write keeps the owner); run inside the container as root.
Usage: python3 scripts/oneoff/rename_v6_to_v42.py [--apply]
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APPLY = '--apply' in sys.argv
SKIP_DIRS = {'.git', '__pycache__', 'copa', 'results_v4', 'results_v5', 'results_mag1', 'results_mag2',
             'results_umbra1', 'results', 'node_modules'}
TEXT_EXT = {'.py', '.sh', '.yaml', '.yml', '.md', '.json', '.txt', '.html', '.js', '.css'}
RESULTS_EXT = {'.yaml', '.json', '.txt'}          # inside results_v6: configs, metadata, tables (logs/csv untouched)
SELF = Path(__file__).resolve()

CODE = [
    (r'DYCON6', 'DYCON42'), (r'dycon6', 'dycon42'), (r'results_v6', 'results_v42'),
    (r'_aborted_tr_A_v6x_20261214', '_aborted_tr_A_v42_K6_20261214'),
    (r'tr_A_v6xK3', 'tr_A_v42'), (r'tr_A_v6x\b', 'tr_A_v42_K6'), (r'tr_A_v6\b', 'tr_A_v42_latent'),
    (r'v6xK3', 'v42'),
    (r'V6XAgent', 'V42Agent'), (r'V6XSmoke', 'V42Smoke'), (r'V6X', 'V42'),
    (r'v6x\.yaml', 'v42.yaml'), (r'\bv6\.yaml', 'v42_latent.yaml'),
    (r'test_v6x', 'test_v42'), (r'test_v6\b', 'test_v42_latent'),
    (r'chain_v6x\b', 'chain_v42_K6'), (r'chain_v6\b', 'chain_v42_latent'),
    (r'host_v6_commit', 'host_v42_latent_commit'), (r'v6_decoder_20261213', 'v42_latent_decoder_20261213'),
    (r'\.v6_ready', '.v42_latent_ready'), (r'\bv6_commit', 'v42_latent_commit'),
    (r'\bv6_compare_S5', 'v42_latent_compare_S5'), (r'\bv6_homogeneity', 'v42_latent_homogeneity'),
    (r'DyCon v6x', 'DyCon v4.2'), (r'DyCon v6\b', 'DyCon v4.2'),
    (r'v6x', 'v42'), (r'V6Agent', 'V42LatentAgent'), (r'V6', 'V42'),
    (r'v6round', 'v42round'), (r'\bv6([A-Z])', r'v42\1'), (r'_v6_', '_v42_'),
    (r'\bv6_', 'v42_'), (r'_v6\b', '_v42'), (r'\bv6\b', 'v42'),
]
PROSE = [(r'\bv6xK3\b', 'v4.2'), (r'\bv6x\b', 'v4.2'), (r'DyCon v6\b', 'DyCon v4.2 latent'),
         (r'\bv6\b', 'v4.2 latent'), (r'\bV6\b', 'v4.2 latent')]
CODE_RE = [(re.compile(a), b) for a, b in CODE]
PROSE_RE = [(re.compile(a), b) for a, b in PROSE]
HIT = re.compile(r'v6|V6|DYCON6|dycon6')


def code_map(s):
    for r, b in CODE_RE:
        s = r.sub(b, s)
    return s


def md_map(s):
    """Markdown: backtick spans and fenced blocks get the code mapping, prose the readable names."""
    out = []
    for i, part in enumerate(re.split(r'(```.*?```|`[^`\n]*`|\[[^\]]*\]\([^)]*\))', s, flags=re.S)):
        if i % 2:
            out.append(code_map(part))
        else:
            for r, b in PROSE_RE:
                part = r.sub(b, part)
            out.append(code_map(part))
    return ''.join(out).replace('latent v4.2 latent', 'v4.2 latent')


def files():
    for p in ROOT.rglob('*'):
        if not p.is_file() or p.resolve() == SELF:
            continue
        rel = p.relative_to(ROOT)
        top = rel.parts[0]
        if top == 'results_v6' or top == 'results_v42':
            if p.suffix in RESULTS_EXT:
                yield p
            continue
        if any(d in SKIP_DIRS for d in rel.parts[:-1]) or top in SKIP_DIRS:
            continue
        if p.suffix in TEXT_EXT or p.name == '.gitignore':
            yield p


changed, residual = [], []
for p in files():
    try:
        s = p.read_text()
    except (UnicodeDecodeError, OSError):
        continue
    if not HIT.search(s):
        continue
    t = md_map(s) if p.suffix == '.md' else code_map(s)
    if t != s:
        changed.append((p.relative_to(ROOT), sum(1 for _ in HIT.finditer(s))))
        if APPLY:
            with open(p, 'w') as f:                 # in place: same inode, same owner
                f.write(t)
    for m in re.finditer(r'.{0,30}(v6|V6).{0,30}', t):
        residual.append('%s: %s' % (p.relative_to(ROOT), m.group(0)))
print('%s %d files' % ('REWROTE' if APPLY else 'WOULD REWRITE', len(changed)))
for rel, n in sorted(changed):
    print('  %4d  %s' % (n, rel))
print('RESIDUAL v6/V6 after mapping: %d' % len(residual))
for r in residual[:40]:
    print('  ' + r)
