#!/usr/bin/env python3
"""One-off (user 2026-12-17): merge results/, results_v4/, results_v42/, results_v5/, results_mag*/ and r_evals/ into

  results/<YYYY-MM-DD>_<label>/{media,data}/       + runs (12 seeds), their tables, the former r_evals analyses
  ablations/<method>/<ablation>/{media,data}/      useful tr_* runs and their tables (method: v4, v4.2, v4.3, A-QMIX,
                                                   COPA; _reference = the 6-seed base run, _tables = shared tables)
  archive/{v5,mag,pre-v4}/{media,data}/            archived runs and records (pre-v4 runs stripped to the light parts)
  archive/markers/<old root>/                      old marker files
  archive/MOVES.tsv                                old<TAB>new|DELETED<TAB>bytes, one line per moved / deleted item
  archive/.reorg_20261217_done                     written last: the reorganization completed

Run folders are moved whole into data/<tag>/ (the code reads their inner structure); only loose files, exports and
r_evals content are split: figures / GIFs / PDFs / HTML / videos under media/, everything else under data/.
The date of a + run is the day of its last S5 final evaluation (later S3 / S4 / invader re-evaluations do not move it).
A results/<tag> copy of a results_v4 run is deleted when each of its files equals, or is a byte prefix of (a log that grew
later), the same file of results_v4/<tag>; tr_AQF2's files that exist only in results/ join results_v4/tr_AQF2 first
(never overwriting). Any other difference keeps the copy, stripped, in archive/pre-v4 (user 2026-12-18).

Run ONCE on the live tree after the campaign and the git merge, as root inside the container (user 2026-12-18):
  docker exec copa_lab_rtx50 python3 /root/marl-copa/scripts/oneoff/reorganize_20261217.py --root /root/marl-copa
                     dry run: prints the plan and writes it to reorganize_20261217_dryrun.txt beside this script
  ... --apply        refuses while a training lock is held, a training / evaluation process is alive, an item is
                     unclassified or a destination exists
  python3 scripts/oneoff/reorganize_20261217.py --selftest
Pure standard library. The git size estimate needs the git checkout (host); in the container it says 'unavailable'.
"""
import argparse
import fcntl
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]       # the git checkout whose .gitignore decides what would be committed
DRYRUN_OUT = Path(__file__).with_name('reorganize_20261217_dryrun.txt')
ROOTS = ('results', 'results_v4', 'results_v42', 'results_v5', 'results_mag1', 'results_mag2', 'results_mag3',
         'r_evals')
MAG_ROOTS = ('results_mag1', 'results_mag2', 'results_mag3')
LEFTOVER_CODE = ('dycon5', 'dycon_mag1', 'dycon_mag2', 'dycon_mag3')      # only __pycache__ left after the git merge
DELETE = {'results_v4/tr_A_v4_fail', 'results_v4/tr_A_v4_eps0_oom', 'results_v42/_aborted_tr_A_v42_K6_20261214',
          'results_v42/probe_lmerge', 'r_evals/failed_20261217'}
DONE = 'archive/.reorg_20261217_done'
DUPLICATES = {'tr_AQF2', 'tr_AQMIX1', 'tr_AQMIX_obs02', 'tr_COPA2', 'tr_COPA_obs02', '+AQMIX_std', '+COPA_std'}
MERGE_FIRST = {'tr_AQF2'}           # its dashboard GIFs / status.json exist only in results/ (user 2026-12-18)
PRE_V4 = re.compile(r'tr_A_old.*|tr_Bego_old.*|.*_f5Mpsi|tr_A2|tr_Bego[23]|tr_AQF1|tr_COPA1|tr_AQMIX2|tr_A_abl_.*')
HEAVY_DIRS = {'checkpoints', 'tensorboard', 'live'}                       # the results_v4 .gitignore light-file rule
HEAVY_FILES = {'metrics.csv', 'events.jsonl'}
MEDIA_EXT = {'.png', '.gif', '.jpg', '.jpeg', '.svg', '.html', '.mp4', '.pdf'}
MAG_RECORD = re.compile(r'.*(compare|paired|outliers).*\.txt|chain_.*\.log')
PLUS_LABELS = (('+v42', 'v42-seeds12'), ('+v4B', 'seeds12-modeB'), ('+', 'seeds12'))   # first prefix wins
PROCS = r'dycon.*(train|run_seeds|final_eval)|chain_[A-Za-z0-9_]*\.sh'
BIG = 95_000_000                                                        # GitHub refuses files > 100 MB
# Loose top-level files: (root, name pattern, destination); R:<label> = results/<file date>_<label>/data,
# ARM = ablations/v4.2/<group 1>/data. The first match wins.
LOOSE = (
    ('results', r'.*', 'archive/pre-v4/data'),
    ('results_v4', r'auxq_.*|chain_auxq\.log', 'ablations/v4/auxQ/data'),
    ('results_v4', r'noplanq_.*|chain_noplanq\.log', 'ablations/v4/noplanQ/data'),
    ('results_v4', r'seeds12_.*|chain_seeds12\.log', 'R:seeds12'),
    ('results_v4', r'chain_final\.log|final_commit\.log', 'results/2026-12-13_final_compare/data'),
    ('results_v4', r'figure_evals\.log', 'results/2026-12-04_figures/data'),
    ('results_v4', r'chain_evals\.log', 'results/2026-12-03_evals/data'),
    ('results_v4', r'chain_20261214\.log', 'ablations/v4.2/_reference/data'),     # Mag2 arm + the tr_A_v42 launch
    ('results_v4', r'fair_.*|chain_fair\.log', 'ablations/A-QMIX/_tables/data'),
    ('results_v4', r'.*', 'ablations/v4/_tables/data'),     # compare, robustness, consensus_vs_comm, obs, mem, v4abl
    ('results_v42', r'v42_latent_.*|chain_v42_latent\.log|run_seeds\.log|gate_3seeds\..*', 'archive/v5/data'),
    ('results_v42', r'v42_12_.*|chain_v42_12\.log', 'R:v42-seeds12'),
    ('results_v42', r'campaign_.*|chain_\d{8}\.log|commit_\d{8}\.log|v42_homogeneity\..*|chain_v42_K6\.log',
     'ablations/v4.2/_tables/data'),
    ('results_v42', r'v42_(compare_S5|outliers|vs_v4_paired)\.txt|chain_v42\.log', 'ablations/v4.2/_reference/data'),
    ('results_v42', r'(?:chain_)?v42_([A-Za-z]+\d*)(?:_compare_S5\.txt|_outliers\.txt|_paired\.txt|\.log)', 'ARM'),
    ('results_v5', r'.*', 'archive/v5/data'),
)
R_EVALS_FILES = ((r'README\.md', 'results'), (r'v42_obs02_.*', 'ablations/v4.2/obs02/data'),
                 (r'v42_best_policy_.*', 'ablations/v4.2/_reference/media'))
R_EVALS_ARCHIVE = ((r'mag\d.*|field_reality_.*', 'archive/mag'), (r'v5fl_.*|v42_latent_.*', 'archive/v5'))
EXPORTS = {'results/exports': ('archive/pre-v4', 'exports/'),
           'results_v4/exports/eval_20261127_225045': ('ablations/v4/_reference', 'eval_20261127_225045/'),
           'results_v4/exports/important_runs_20261201': ('results/2026-12-01_important_runs', '')}


class Refused(Exception):
    pass


def lsize(p):
    try:
        return os.lstat(p).st_size
    except OSError:                                  # vanished while a run was writing
        return None


def walk(top, light=False):
    """([(file, size)], [(heavy item, size)]) under top; light=True puts the heavy items aside."""
    top = Path(top)
    if not top.is_dir() or top.is_symlink():
        s = lsize(top)
        return ([(top, s)] if s is not None else []), []
    files, heavy = [], []
    for d, dirs, names in os.walk(top):
        if light:
            for x in [x for x in dirs if x in HEAVY_DIRS]:
                dirs.remove(x)
                heavy.append((Path(d, x), sum(s for _, s in walk(Path(d, x))[0])))
        for n in names:
            p, s = Path(d, n), lsize(Path(d, n))
            if s is None:
                continue
            if light and (n in HEAVY_FILES or (Path(d).name == 'best_val' and n.endswith('opt.th'))):
                heavy.append((p, s))
            else:
                files.append((p, s))
    return files, heavy


def day(t):
    return time.strftime('%Y-%m-%d', time.localtime(t))


def newest(p):
    return max((os.lstat(f).st_mtime for f, _ in walk(p)[0]), default=os.lstat(p).st_mtime)


def finished(run):
    """Day of the run's last S5 final evaluation (any eval.json, then any file, if it has none)."""
    evals = list(run.glob('*/*/evals/S5_best_*/eval.json')) or list(run.rglob('eval.json'))
    return day(max(e.stat().st_mtime for e in evals)) if evals else day(newest(run))


def ablation(tag):
    """(method, ablation) of a tr_* tag, or None."""
    m = re.fullmatch(r'tr_(A|Bego)_v(\d)(\d?)(?:_(.+))?', tag)
    if m:
        mode, major, minor, arm = m.groups()
        method = f'v{major}.{minor}' if minor else f'v{major}'
        if mode == 'Bego':
            return method, 'modeB' + (f'_{arm}' if arm else '')
        return method, arm or '_reference'
    if tag.startswith('tr_AQ'):
        return 'A-QMIX', tag[3:]
    if tag.startswith('tr_COPA'):
        return 'COPA', tag[3:]
    return None


def is_prefix(p, q):
    """The bytes of file p start file q (equal files included)."""
    with open(p, 'rb') as a, open(q, 'rb') as b:
        try:
            while True:
                x = a.read(1 << 20)
                if not x:
                    return True
                if b.read(len(x)) != x:
                    return False
        finally:
            for f in (a, b):                          # 40 GB of reads: keep the page cache for the trainings
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def compare(a, b, merge=False):
    """(verdict, why, files only in a): 'identical' / 'prefix' (some files grew later in b) when every file of a equals,
    or is a byte prefix of, the same file of b (files only in b are fine; with merge, files only in a are too: they
    join b first), else 'differs'."""
    if not b.is_dir():
        return 'differs', 'no results_v4 copy', []
    fa = {f.relative_to(a): s for f, s in walk(a)[0]}
    fb = {f.relative_to(b): s for f, s in walk(b)[0]}
    only = sorted(r for r in fa if r not in fb)
    changed = sorted(r for r in fa if r in fb and (fb[r] < fa[r] or not is_prefix(a / r, b / r)))
    grown = [r for r in fa if r in fb and fb[r] > fa[r] and r not in changed]
    why = (f'{len(fa)} files: {len(only)} only here{" (join results_v4 first)" if merge and only else ""}, '
           f'{len(grown)} grown later in results_v4 (this copy is a prefix), {len(changed)} changed; '
           f'{len(set(fb) - set(fa))} only in results_v4')
    bad = changed + ([] if merge else only)
    if bad:
        return 'differs', f'{why}; first: {[str(r) for r in bad[:3]]}', []
    return ('prefix' if grown else 'identical'), why, only


def held(lock):
    try:
        fd = os.open(lock, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def training_processes():
    r = subprocess.run(['pgrep', '-af', PROCS], capture_output=True, text=True)
    return r.stdout.splitlines()


class Plan:
    def __init__(self, root):
        self.root = Path(root)
        self.moves, self.deletes, self.after = [], [], []     # (src, dst, bytes), (src, bytes, why), (dst file, bytes)
        self.merges = []                                     # (src, results_v4 path, final path, bytes)
        self.dups, self.notes, self.unclassified, self.locks = [], [], [], []

    def rel(self, p):
        return Path(p).relative_to(self.root).as_posix()

    def move(self, src, dst, light=False):
        files, heavy = walk(src, light)
        for h, s in heavy:
            self.deletes.append((self.rel(h), s, 'heavy part of an archived run'))
        self.moves.append((self.rel(src), dst, sum(s for _, s in files)))
        self.after += [((Path(dst) / f.relative_to(src)).as_posix() if f != Path(src) else dst, s) for f, s in files]

    def delete(self, p, why):
        self.deletes.append((self.rel(p), sum(s for _, s in walk(p)[0]), why))

    def split(self, src, base, prefix=''):
        """Every file of src to base/media/ or base/data/ + prefix + its sub-path; __pycache__ is deleted."""
        for f, _ in walk(src)[0]:
            r = f.relative_to(src).as_posix() if Path(src).is_dir() else f.name
            if '__pycache__' in f.parts:
                continue
            kind = 'media' if f.suffix.lower() in MEDIA_EXT else 'data'
            self.move(f, f'{base}/{kind}/{prefix}{r}')
        for d in (sorted(Path(src).rglob('__pycache__')) if Path(src).is_dir() else ()):
            self.delete(d, 'python cache')


def build(root):
    """The full plan for the tree at root (read-only)."""
    P, root = Plan(root), Path(root)
    for r in ROOTS:
        if not (root / r).is_dir():
            continue
        for p in sorted((root / r).iterdir()):
            place(P, r, p)
    for d in LEFTOVER_CODE:
        if (root / d).is_dir():
            rest = [f for f, _ in walk(root / d)[0] if '__pycache__' not in f.parts]
            if rest:
                P.notes.append(f'kept {d}/: {len(rest)} files besides __pycache__ (the git merge has not removed it)')
            else:
                P.delete(root / d, 'code folder removed by git, only __pycache__ left')
    dst = {s: d for s, d, _ in P.moves}
    for i, (src, mid, _, n) in enumerate(P.merges):          # where results_v4/<tag> ends up
        run = '/'.join(mid.split('/')[:2])
        P.merges[i] = (src, mid, dst[run] + mid[len(run):], n)
        P.after.append((P.merges[i][2], n))
    return P


def place(P, r, p):
    name, rel = p.name, f'{r}/{p.name}'
    if rel in DELETE:
        return P.delete(p, 'user 2026-12-17: delete')
    if rel == 'results/README.md':          # the new layout's README (tracked on reorg-v43) stays
        return
    if name == '.train.lock':
        if held(p):
            P.locks.append(rel)
        return P.delete(p, 'training lock (the shared lock is results/.train.lock from now on)')
    if name.startswith('.'):
        return P.move(p, f'archive/markers/{r}/{name}')
    if r in MAG_ROOTS:
        if p.is_file() and MAG_RECORD.fullmatch(name):
            return P.move(p, f'archive/mag/data/{name}')
        return P.delete(p, 'Mag run / probe (record kept in archive/mag/data)')
    if r == 'r_evals':
        return place_r_evals(P, p)
    if p.is_file():
        return place_loose(P, r, p)
    if rel in EXPORTS:
        return P.split(p, *EXPORTS[rel])
    if rel == 'results_v4/exports':
        for e in sorted(p.iterdir()):
            if f'{rel}/{e.name}' in EXPORTS:
                P.split(e, *EXPORTS[f'{rel}/{e.name}'])
            else:
                P.unclassified.append(f'{rel}/{e.name}')
        return
    if r == 'results_v5' or name == 'tr_A_v42_latent':
        return P.move(p, f'archive/v5/data/{name}')
    if r == 'results':
        if name in DUPLICATES:
            v4 = p.parent.parent / 'results_v4' / name
            verdict, why, only = compare(p, v4, merge=name in MERGE_FIRST)
            P.dups.append((name, verdict, why))
            if verdict == 'differs':
                return P.move(p, f'archive/pre-v4/data/{name}', light=True)
            P.merges += [(P.rel(p / r), P.rel(v4 / r), None, lsize(p / r)) for r in only]
            return P.delete(p, f'duplicate of results_v4/{name} ({verdict})')
        if PRE_V4.fullmatch(name):
            return P.move(p, f'archive/pre-v4/data/{name}', light=True)
        return P.unclassified.append(rel)
    if name == '+v4A_noCons':
        return P.move(p, f'ablations/v4/noCons_12seeds/data/{name}')
    if name.startswith('+'):
        label = next(lab for pre, lab in PLUS_LABELS if name.startswith(pre))
        return P.move(p, f'results/{finished(p)}_{label}/data/{name}')
    ab = ablation(name)
    if ab:
        return P.move(p, f'ablations/{ab[0]}/{ab[1]}/data/{name}')
    P.unclassified.append(rel)


def place_loose(P, r, p):
    for root, pat, dst in LOOSE:
        m = re.fullmatch(pat, p.name) if root == r else None
        if not m:
            continue
        if dst.startswith('R:'):
            dst = f'results/{day(p.stat().st_mtime)}_{dst[2:]}/data'
        elif dst == 'ARM':
            dst = f'ablations/v4.2/{m.group(1)}/data'
        return P.move(p, f'{dst}/{p.name}')
    P.unclassified.append(P.rel(p))


def place_r_evals(P, p):
    name = p.name
    if p.is_file():
        for pat, dst in R_EVALS_FILES:
            if re.fullmatch(pat, name):
                if dst == 'results' and (P.root / 'results' / name).exists():    # a new results/README.md wins
                    dst = 'archive/markers/r_evals'
                return P.move(p, f'{dst}/{name}')
        return P.split(p, f'results/{day(p.stat().st_mtime)}_r_evals')
    for pat, base in R_EVALS_ARCHIVE:
        if re.fullmatch(pat, name):
            return P.split(p, base, f'{name}/')
    m = re.fullmatch(r'(.+)_(\d{4})(\d\d)(\d\d)', name)
    P.split(p, f'results/{m[2]}-{m[3]}-{m[4]}_{m[1]}' if m else f'results/{day(newest(p))}_{name}')


def problems(P):
    """Reasons to refuse --apply (empty = safe)."""
    out = [f'training lock held: {x}' for x in P.locks]
    out += [f'training / evaluation process alive: {x[:150]}' for x in training_processes()]
    out += [f'unclassified: {x}' for x in P.unclassified]
    dsts = [d for _, d, _ in P.moves]
    seen = set(dsts)
    out += [f'destination exists: {d}' for d in dsts + [m for _, m, _, _ in P.merges] if os.path.lexists(P.root / d)]
    out += [f'destination used twice: {d}' for d, c in Counter(dsts).items() if c > 1]
    out += [f'destination inside another moved item: {d}' for d in dsts
            if any(a.as_posix() in seen for a in Path(d).parents)]
    if (P.root / 'archive/MOVES.tsv').exists():
        out.append('destination exists: archive/MOVES.tsv')
    return out


def rm(p):
    if p.is_dir() and not p.is_symlink():
        shutil.rmtree(p)
    elif os.path.lexists(p):
        p.unlink()


def prune(d):
    """Remove the empty folders under d, bottom-up."""
    for x, _, _ in sorted(os.walk(d), key=lambda w: -len(w[0])):
        if not os.listdir(x):
            os.rmdir(x)


def apply(P):
    bad = problems(P)
    if bad:
        raise Refused('\n'.join(bad))
    root = P.root
    (root / 'archive').mkdir(exist_ok=True)
    with open(root / 'archive/MOVES.tsv', 'x') as log:
        log.write('old\tnew\tbytes\n')
        for src, mid, final, n in P.merges:          # into results_v4/<tag> before results/<tag> is deleted
            (root / mid).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(root / src), str(root / mid))
            log.write(f'{src}\t{final}\t{n}\n')
            log.flush()
        for src, n, _ in P.deletes:                  # heavy parts first: the light rest of the run moves after
            rm(root / src)
            log.write(f'{src}\tDELETED\t{n}\n')
            log.flush()
        for src, dst, n in P.moves:
            (root / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(root / src), str(root / dst))
            log.write(f'{src}\t{dst}\t{n}\n')
            log.flush()
    for r in ROOTS:
        if (root / r).is_dir():
            prune(root / r)
    left = [P.rel(f) for r in ROOTS if r != 'results' and (root / r).exists() for f, _ in walk(root / r)[0]]
    (root / DONE).touch()                           # last: a crash before it leaves no 'done' (after_campaign checks it)
    return left


def git_ignored(paths):
    """The subset of paths (relative to the marl-copa dir) the .gitignore files of REPO ignore; None if git fails."""
    try:
        r = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin', '-z'], cwd=REPO, capture_output=True,
                           input='\0'.join(paths).encode())
    except OSError:
        return None
    return set(r.stdout.decode().split('\0')) - {''} if r.returncode in (0, 1) else None


def h(n):
    for unit in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024


def report(P, mode):
    L = [f'# reorganize_20261217 {mode} - root {P.root} - {time.strftime("%Y-%m-%d %H:%M")}', '']
    bad = problems(P)
    L += ['## --apply would refuse now' if bad else '## --apply preflight: OK'] + [f'  {b}' for b in bad] + ['']
    L += ['## Duplicates results/<tag> vs results_v4/<tag> (deleted unless "differs"; "differs" = archive/pre-v4)']
    L += [f'  {t:16s} {v:9s} {w}' for t, v, w in P.dups] + ['']
    ign = git_ignored([p for p, _ in P.after])
    key = lambda d: '/'.join(d.split('/')[:3 if d.startswith('ablations/') else 2])       # noqa: E731
    groups = {}
    for _, d, n in P.moves:
        c, b, _ = groups.get(key(d), (0, 0, 0))
        groups[key(d)] = (c + 1, b + n, 0)
    for p, s in P.after:
        if ign is not None and p not in ign:
            c, b, t = groups[key(p)]
            groups[key(p)] = (c, b, t + s)
    L += [f'## Destination folders ({len(groups)}): items moved, size on disk, size git would add']
    L += [f'  {k:45s} {c:5d} items {h(b):>10s} {h(t):>10s}' for k, (c, b, t) in sorted(groups.items())] + ['']
    L += [f'## Moves ({len(P.moves)}, {h(sum(n for *_, n in P.moves))})']
    L += [f'  MOVE {h(n):>10s}  {s} -> {d}' for s, d, n in P.moves] + ['']
    L += [f'## Merged into results_v4/<tag> before the results/ copy is deleted ({len(P.merges)})']
    L += [f'  MERGE {h(n):>9s}  {s} -> {m} (ends in {f})' for s, m, f, n in P.merges] + ['']
    L += [f'## Deletions ({len(P.deletes)}, {h(sum(n for _, n, _ in P.deletes))})']
    L += [f'  DEL  {h(n):>10s}  {s}   ({w})' for s, n, w in P.deletes] + ['']
    L += ['## Notes'] + [f'  {x}' for x in P.notes] + ['']
    if ign is None:
        L += ['## Git estimate: unavailable (git check-ignore failed)']
    else:
        tracked = [(p, s) for p, s in P.after if p not in ign]
        big = [(p, s) for p, s in tracked if s >= BIG]
        L += [f'## Git estimate (.gitignore of {REPO})',
              f'  files after the move: {len(P.after)} ({h(sum(s for _, s in P.after))})',
              f'  not ignored, git would add: {len(tracked)} files ({h(sum(s for _, s in tracked))})']
        for top in ('results', 'ablations', 'archive'):
            t = [s for p, s in tracked if p.startswith(top + '/')]
            L.append(f'    {top + "/":11s} {len(t):6d} files {h(sum(t)):>10s}')
        L += [f'  files >= {BIG // 1_000_000} MB not ignored: {len(big)}'] + [f'    {h(s)}  {p}' for p, s in big]
    return '\n'.join(L) + '\n'


def selftest():
    global training_processes
    training_processes = lambda: []                                       # noqa: E731 (the live campaign runs)

    def mk(root, rel, data=b'x', when=None):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        if when:
            t = time.mktime(time.strptime(when, '%Y-%m-%d %H:%M'))
            os.utime(p, (t, t))

    def tree(root):
        for rel in ('results/tr_A2/dycon/seed1001/best_val/agent.th', 'results/tr_A2/dycon/seed1001/best_val/opt.th',
                    'results/tr_A2/dycon/seed1001/checkpoints/step_1/agent.th',
                    'results/tr_A2/dycon/seed1001/metrics.csv',
                    'results/tr_A2/dycon/seed1001/evals/S5_best_1/eval.json',
                    'results/tr_A2/dycon/seed1001/evals/S5_best_1/events.jsonl', 'results/ablation_study.log',
                    'results/exports/eval_1/table.png', 'results_v4/tr_A_v4/dycon/seed1001/best_val/agent.th',
                    'results_v4/tr_A_v4_eps0/x', 'results_v4/tr_Bego_v4_c30/x', 'results_v4/tr_Bego_v4/x',
                    'results_v4/tr_A_v4_fail/x', 'results_v4/+v4A_noCons/x', 'results_v4/.final_ready',
                    'results_v4/.train.lock', 'results_v4/tr_AQF2/a.json', 'results_v4/tr_AQF2/extra.json',
                    'results_v4/tr_AQ_comm/x', 'results_v4/tr_COPA_obs02/x', 'results_v4/consensus_vs_comm_S5.txt',
                    'results_v42/tr_A_v42/x', 'results_v42/tr_A_v42_job0/x', 'results_v42/v42_job0_paired.txt',
                    'results_v42/chain_v42_job0.log', 'results_v42/tr_A_v42_latent/x', 'results_v5/+v5A_fl/x',
                    'results_mag1/tr_A_mag1/x', 'results_mag1/mag1_compare_S5.txt', 'results_mag1/other.json',
                    'r_evals/plan_knockout_20261210/fig.png', 'r_evals/plan_knockout_20261210/v4_std/summary.txt',
                    'r_evals/plan_knockout_20261210/__pycache__/k.pyc', 'r_evals/mag2_field_20261214/a.png',
                    'r_evals/mag2_field_20261214/a.py', 'r_evals/README.md', 'r_evals/failed_20261217/x',
                    'dycon5/__pycache__/a.pyc', 'dycon_mag1/__pycache__/agent.pyc', 'archive/v5/dycon5/agent.py',
                    'dycon_mag3/agent.py', 'results/tr_AQF2/a.json', 'results/tr_AQF2/dashboard/s.gif',
                    'results/+COPA_std/a.json', 'results/+COPA_std/only.gif', 'results_v4/+COPA_std/a.json'):
            mk(root, rel)        # after the git merge: dycon5 and dycon_mag1 hold only __pycache__; mag3 = not merged
        mk(root, 'results/tr_COPA2/a.json', b'old')
        mk(root, 'results_v4/tr_COPA2/a.json', b'new')
        mk(root, 'results/tr_AQMIX1/logs/r.log', b'ab')                     # a log that grew later in results_v4
        mk(root, 'results_v4/tr_AQMIX1/logs/r.log', b'abc')
        mk(root, 'results_v4/+v4A_std/dycon/seed1001/evals/S5_best_1/eval.json', when='2026-12-04 12:00')
        mk(root, 'results_v4/+v4A_std/dycon/seed1001/evals/S3_best_2/eval.json', when='2026-12-16 21:00')
        mk(root, 'results_v42/+v42A/dycon/seed1001/evals/S5_best_1/eval.json', when='2026-12-16 15:00')
        mk(root, 'results_v4/seeds12_compare_S5.txt', when='2026-12-06 21:11')

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tree(root)
        P = build(root)
        mv = {s: d for s, d, _ in P.moves}
        dl = {s for s, _, _ in P.deletes}
        want = {'results_v4/tr_A_v4': 'ablations/v4/_reference/data/tr_A_v4',
                'results_v4/tr_A_v4_eps0': 'ablations/v4/eps0/data/tr_A_v4_eps0',
                'results_v4/tr_Bego_v4': 'ablations/v4/modeB/data/tr_Bego_v4',
                'results_v4/tr_Bego_v4_c30': 'ablations/v4/modeB_c30/data/tr_Bego_v4_c30',
                'results_v4/tr_AQ_comm': 'ablations/A-QMIX/AQ_comm/data/tr_AQ_comm',
                'results_v4/tr_COPA_obs02': 'ablations/COPA/COPA_obs02/data/tr_COPA_obs02',
                'results_v4/+v4A_noCons': 'ablations/v4/noCons_12seeds/data/+v4A_noCons',
                'results_v4/+v4A_std': 'results/2026-12-04_seeds12/data/+v4A_std',
                'results_v4/seeds12_compare_S5.txt': 'results/2026-12-06_seeds12/data/seeds12_compare_S5.txt',
                'results_v4/consensus_vs_comm_S5.txt': 'ablations/v4/_tables/data/consensus_vs_comm_S5.txt',
                'results_v4/.final_ready': 'archive/markers/results_v4/.final_ready',
                'results_v42/tr_A_v42': 'ablations/v4.2/_reference/data/tr_A_v42',
                'results_v42/tr_A_v42_job0': 'ablations/v4.2/job0/data/tr_A_v42_job0',
                'results_v42/v42_job0_paired.txt': 'ablations/v4.2/job0/data/v42_job0_paired.txt',
                'results_v42/chain_v42_job0.log': 'ablations/v4.2/job0/data/chain_v42_job0.log',
                'results_v42/tr_A_v42_latent': 'archive/v5/data/tr_A_v42_latent',
                'results_v42/+v42A': 'results/2026-12-16_v42-seeds12/data/+v42A',
                'results_v5/+v5A_fl': 'archive/v5/data/+v5A_fl',
                'results_mag1/mag1_compare_S5.txt': 'archive/mag/data/mag1_compare_S5.txt',
                'results/tr_A2': 'archive/pre-v4/data/tr_A2',
                'results/tr_COPA2': 'archive/pre-v4/data/tr_COPA2',
                'results/+COPA_std': 'archive/pre-v4/data/+COPA_std',
                'results/ablation_study.log': 'archive/pre-v4/data/ablation_study.log',
                'results/exports/eval_1/table.png': 'archive/pre-v4/media/exports/eval_1/table.png',
                'r_evals/plan_knockout_20261210/fig.png': 'results/2026-12-10_plan_knockout/media/fig.png',
                'r_evals/plan_knockout_20261210/v4_std/summary.txt':
                    'results/2026-12-10_plan_knockout/data/v4_std/summary.txt',
                'r_evals/mag2_field_20261214/a.png': 'archive/mag/media/mag2_field_20261214/a.png',
                'r_evals/mag2_field_20261214/a.py': 'archive/mag/data/mag2_field_20261214/a.py',
                'r_evals/README.md': 'results/README.md'}
        assert all(mv.get(s) == d for s, d in want.items()), {s: mv.get(s) for s, d in want.items() if mv.get(s) != d}
        assert {'results_v4/tr_A_v4_fail', 'results_v4/.train.lock', 'results/tr_AQF2', 'results/tr_AQMIX1',
                'results_mag1/tr_A_mag1', 'results_mag1/other.json', 'r_evals/failed_20261217', 'dycon5', 'dycon_mag1',
                'r_evals/plan_knockout_20261210/__pycache__', 'results/tr_A2/dycon/seed1001/checkpoints',
                'results/tr_A2/dycon/seed1001/best_val/opt.th'} <= dl, dl
        assert 'dycon_mag3' not in dl and not P.unclassified, P.unclassified
        assert any(n.startswith('kept dycon_mag3/') for n in P.notes), P.notes
        assert {t: v for t, v, _ in P.dups} == {'tr_AQF2': 'identical', 'tr_AQMIX1': 'prefix', 'tr_COPA2': 'differs',
                                                '+COPA_std': 'differs'}, P.dups
        aqf2 = 'ablations/A-QMIX/AQF2/data/tr_AQF2/dashboard/s.gif'
        assert [(s, f) for s, _, f, _ in P.merges] == [('results/tr_AQF2/dashboard/s.gif', aqf2)], P.merges
        best = 'results/2026-12-04_seeds12/data/+v4A_std/dycon/seed1005'    # committed whole except TensorBoard
        pre = 'archive/pre-v4/data/t'                                       # pre-v4: only the numbers (user 2026-12-18)
        heavy = {'ablations/v4/eps0/data/t/dycon/seed1001/checkpoints/s/agent.th', f'{best}/tensorboard/e',
                 f'{pre}/dycon/seed1001/best_val/opt.th', f'{pre}/dycon/seed1001/best_val/agent.th',
                 f'{pre}/dycon/seed1001/strategy/step_1.npz', f'{pre}/dashboard/d/best_policy.gif',
                 f'{pre}/dycon/seed1001/metrics.csv', 'archive/pre-v4/media/exports/e/table.png'}
        light = {'archive/v5/data/t/dycon/seed1001/best_val/agent.th', f'{best}/checkpoints/s/a.th',
                 f'{pre}/dycon/seed1001/best_val/effective_config.yaml', f'{pre}/evals/S5_best_1.json',
                 f'{pre}/logs/dycon-seed1001.log', 'archive/pre-v4/data/chain_v2.log', f'{pre}/robust/r/summary.txt'}
        ign = git_ignored(sorted(heavy | light))
        if ign is None:                                                     # the container has no git checkout
            print('selftest: git unavailable, .gitignore rules not checked')
        else:
            assert ign == heavy, (ign - heavy, heavy - ign)
        left = apply(P)
        assert not left, left
        assert (root / 'archive/pre-v4/data/tr_A2/dycon/seed1001/best_val/agent.th').exists()
        for gone in ('best_val/opt.th', 'checkpoints', 'metrics.csv', 'evals/S5_best_1/events.jsonl'):
            assert not (root / 'archive/pre-v4/data/tr_A2/dycon/seed1001' / gone).exists(), gone
        assert (root / 'results/2026-12-04_seeds12/data/+v4A_std/dycon/seed1001/evals/S3_best_2/eval.json').exists()
        assert (root / 'results/README.md').exists() and (root / 'dycon_mag3/agent.py').exists()
        assert (root / 'archive/v5/dycon5/agent.py').exists() and (root / aqf2).exists()
        assert (root / 'archive/pre-v4/data/+COPA_std/only.gif').exists()
        assert not any((root / r).exists() for r in ROOTS if r != 'results') and not (root / 'dycon5').exists()
        lines = (root / 'archive/MOVES.tsv').read_text().splitlines()
        assert 'results_v4/tr_A_v4\tablations/v4/_reference/data/tr_A_v4\t1' in lines
        assert f'results/tr_AQF2/dashboard/s.gif\t{aqf2}\t1' in lines
        assert 'results_v4/tr_A_v4_fail\tDELETED\t1' in lines
        assert len(lines) == 1 + len(P.moves) + len(P.deletes) + len(P.merges) and (root / DONE).exists()
    with tempfile.TemporaryDirectory() as tmp:     # a results/README.md from the git merge stays; the old one is archived
        root = Path(tmp)
        tree(root)
        mk(root, 'results/README.md')
        mv = {s: d for s, d, _ in build(root).moves}
        assert 'results/README.md' not in mv and mv['r_evals/README.md'] == 'archive/markers/r_evals/README.md', mv
    for case in ('exists', 'lock', 'unclassified'):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree(root)
            fd = None
            if case == 'exists':
                mk(root, 'ablations/v4/_reference/data/tr_A_v4/x')
            elif case == 'lock':
                fd = os.open(root / 'results_v4/.train.lock', os.O_RDONLY)
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                mk(root, 'results_v42/weird_probe/x')
            try:
                apply(build(root))
                raise AssertionError(f'{case}: not refused')
            except Refused as e:
                assert {'exists': 'destination exists: ablations/v4/_reference/data/tr_A_v4',
                        'lock': 'training lock held: results_v4/.train.lock',
                        'unclassified': 'unclassified: results_v42/weird_probe'}[case] in str(e), str(e)
                assert not (root / 'archive/MOVES.tsv').exists() and (root / 'results_v4/tr_A_v4').exists()
                assert not (root / DONE).exists()
            finally:
                if fd is not None:
                    os.close(fd)
    print('selftest OK')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', help='the marl-copa folder to reorganize')
    ap.add_argument('--apply', action='store_true', help='execute the plan (default: dry run)')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.root:
        ap.error('--root is required')
    P = build(a.root)
    text = report(P, 'APPLY' if a.apply else 'DRY RUN')
    print(text)
    if not a.apply:
        DRYRUN_OUT.write_text(text)
        return
    try:
        left = apply(P)
    except Refused as e:
        sys.exit(f'REFUSED:\n{e}')
    print(f'done: {len(P.moves)} moves, {len(P.deletes)} deletions, log archive/MOVES.tsv')
    if left:
        print('left behind in the old roots:\n  ' + '\n  '.join(left))


if __name__ == '__main__':
    main()
