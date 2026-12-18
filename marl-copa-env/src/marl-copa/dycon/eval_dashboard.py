"""Dashboard of the final-evaluation metrics only (separate from the training dashboard).

Usage (inside the container, from the project root; or ``bash scripts/eval_dashboard.sh``)::

    python3 -B -m dycon.eval_dashboard [--run TAG ...] [--logdir DATA_DIR] [--port 8090]

* Its own command and port (the next free port is used if the given one is busy). It does
  NOT start TensorBoard and does not need a training run to be active.
* Reads only the ``eval.json`` files written by ``python3 -B -m dycon.evaluate --run TAG``
  (``<logdir>/<TAG>/<method>/seed<N>/evals/<set>_<ckpt>_<time>/eval.json``).
* Select one or more launches / methods / seeds (baselines appear as soon as they have
  evaluations), the evaluation set and the checkpoint. For each selected evaluation:
  mean +/- std of reward, defenses succeeded, defenses failed, resources collected and
  deliveries, observation mode, checkpoint step, evaluation time, and box plots of every
  metric over the scenarios. Comparison table (mean +/- std, 95 % CI; run rows = mean +/- std
  over seeds) and a box-plot chart per run (scenarios pooled over its seeds) or per seed.
* Box plots (Tukey): box Q1-Q3, line median, diamond mean, whiskers to the furthest value
  within 1.5 IQR of the box, dots beyond. Undefined values (success rate without invaders) skipped.

Save button (user, 2026-11-22; folder asked since 2026-12-01): ``/api/export?ids=ID,...&boxmode=boxrun|boxseed&name=N``
writes the box plots of every metric, the comparison table and the training graph of the selected evaluations to
``results/<YYYY-MM-DD>_<N>/media/`` (today; :mod:`dycon.export`; an existing ``results/<YYYY-MM-DD>_<N>`` is refused,
so nothing is overwritten; was ``r_evals/<N>/`` until 2026-12-17).

Training graph (user, 2026-11-30 / 2026-12-01): after the box plot and the table, ONE graph with every selected run:
the mean +/- std over its seeds of the Val reward during training (``val_history.csv``: the greedy reward on the Val
scenarios at every checkpoint, the curve the best policy is chosen on), coloured like its run's box, a legend, and one
circle per run at the mean best policy (mean step / mean score of the seeds' ``best_val.json``). The Save button also
writes it (``training_curves.png`` / ``.csv``).

Routes: ``/`` page, ``/api/evals`` every evaluation found (newest first), ``/api/episodes?eval=ID``
the per-scenario values of one evaluation (box plots), ``/api/curves?ids=ID,...`` the training curves of
those evaluations' runs, ``/img?eval=ID&name=FILE`` the PNG
histograms of one evaluation (still written by the final evaluation; no longer shown on the page).
"""
import argparse
import json
import re
import time
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dycon import paths
from dycon.eval_metrics import LABELS, METRICS, SHORT

RESULTS = paths.results_root('dycon')
DEFAULT_PORT = 8090
FIGURES = ('final_eval_hist.png', 'final_eval_metrics.png')
CARD_METRICS = ('reward', 'defenses_succeeded', 'defenses_failed', 'resources_collected', 'deliveries')
EMPTY_HELP = ('No evaluations yet. Evaluate a finished launch (all its seeds at once) inside the container:\n'
              '  python3 -B -m dycon.evaluate --run <TAG>          (e.g. --run T_run3; --list-runs shows the tags)\n'
              'or from the host:\n'
              '  bash scripts/final_eval.sh --run <TAG>')


def method_labels():
    """Display label of each method (``assumptions.eval_method_labels``; editable in the config)."""
    from dycon.config import load
    try:
        return dict(load(None, {}).assumptions.eval_method_labels)
    except Exception:
        return {}


def matches(eval_id, runs):
    """True if ``eval_id`` belongs to one of ``runs`` (a tag ``TAG`` or a seed id ``TAG/<method>/seed<N>``)."""
    return not runs or any(eval_id == r or eval_id.startswith(r.rstrip('/') + '/') for r in runs)


def find_evals(logdir=RESULTS, labels=None, runs=None):
    """Every ``eval.json`` under ``logdir`` as a compact record (newest first).

    ``runs``: only these runs (tags or seed ids, as ``dycon.final_eval --list-runs`` prints them); None = all.

    Returns:
        List of dicts: id (path of the eval folder relative to ``logdir``), tag, run, method,
        label, seed, set, checkpoint, checkpoint_step, obs_mode, episodes, evaluated_local,
        evaluated_utc, metrics (mean / std / ci95 / n / median / min / max per metric),
        pooled success rate, figures.
    """
    logdir = Path(logdir)
    labels = method_labels() if labels is None else labels
    out = []
    for ev in logdir.glob('*/*/seed*/evals/*/eval.json'):
        try:
            data = json.loads(ev.read_text())
        except (OSError, ValueError):
            continue
        folder = ev.parent
        rel = folder.relative_to(logdir).as_posix()
        if not matches(rel, runs):
            continue
        tag = rel.split('/')[0]
        metrics = {m: {k: data['metrics'].get(m, {}).get(k) for k in ('mean', 'std', 'ci95', 'n', 'median', 'min', 'max')}
                   for m in METRICS}
        out.append(dict(id=rel, tag=tag, run=data.get('run'), method=data.get('method'),
                        label=labels.get(data.get('method'), data.get('method')), seed=data.get('seed'),
                        set=data.get('set'), checkpoint=data.get('checkpoint'),
                        checkpoint_step=data.get('checkpoint_step'), obs_mode=data.get('obs_mode', 'A'),
                        sensing=data.get('sensing'),
                        episodes=data.get('episodes'), evaluated_local=data.get('evaluated_local'),
                        evaluated_utc=data.get('evaluated_utc') or '', metrics=metrics,
                        pooled=data.get('defense_success_rate_pooled'),
                        figures=[f for f in FIGURES if (folder / f).exists()]))
    out.sort(key=lambda e: e['evaluated_utc'], reverse=True)
    return out


def api_evals(logdir=RESULTS, runs=None):
    """Payload of ``/api/evals`` (only ``runs`` if given)."""
    evals = find_evals(logdir, runs=runs)
    return dict(logdir=str(logdir), runs=list(runs or []), evals=evals, metrics=list(METRICS), card_metrics=list(CARD_METRICS),
                labels=dict(LABELS), short=dict(SHORT), sets=sorted({e['set'] for e in evals}),
                empty_help=None if evals else EMPTY_HELP, generated=time.time())


def eval_folder(logdir, eval_id):
    """Resolved ``<logdir>/<TAG>/<method>/seed<N>/evals/<set>_<ckpt>_<time>`` folder, or None if not allowed."""
    if not eval_id:
        return None
    root = Path(logdir).resolve()
    folder = (root / eval_id).resolve()
    if root not in folder.parents or folder.name.count('_') < 2 or folder.parent.name != 'evals':
        return None
    return folder


def figure_path(logdir, eval_id, name):
    """Path of a figure of one evaluation, or None if the request is not allowed."""
    folder = eval_folder(logdir, eval_id) if name in FIGURES else None
    return folder / name if folder is not None and (folder / name).exists() else None


def episode_values(logdir, eval_id):
    """Per-scenario values of every metric of one evaluation (``{metric: [v, ...]}``, None = undefined),
    for the box plots; None if the evaluation is unknown / not allowed."""
    folder = eval_folder(logdir, eval_id)
    try:
        data = json.loads((folder / 'eval.json').read_text())
    except (TypeError, OSError, ValueError):
        return None
    per = data.get('per_episode') or {}
    return {m: (data.get('episode_rewards') if m == 'reward' else per.get(m)) or [] for m in METRICS}


SAVE_ROOT = paths.ROOT / 'results'           # saved dashboard figures: results/<date>_<name>/media (user 2026-12-17)
SAVE_NAME = re.compile(r'^[A-Za-z0-9._-]{1,80}$')


def save_folder(name, root=None):
    """``(results/<YYYY-MM-DD>_<name>/media, None)`` (today) for a new name, else ``(None, reason)``
    (reason 'exists' -> HTTP 409: ``results/<YYYY-MM-DD>_<name>`` already exists)."""
    from datetime import date
    root = Path(root) if root else SAVE_ROOT
    if not name or not SAVE_NAME.match(name) or name in ('.', '..'):
        return None, 'invalid folder name (letters, digits, . _ - only)'
    target = root / ('%s_%s' % (date.today().isoformat(), name))
    if target.exists():
        return None, 'exists'
    return target / 'media', None


def give_to_owner(folder):
    """chown a saved folder (and its files) to the owner of its parent (the dashboard runs as root in the container)."""
    import os
    try:
        st = folder.parent.stat()
        for p in [folder] + list(folder.rglob('*')):
            os.chown(p, st.st_uid, st.st_gid)
    except OSError:
        pass


def training_curve(logdir, eval_id):
    """Val reward during training of the run of one evaluation, or None (unknown evaluation / no history).

    Returns:
        ``{steps: [...], val: [...], best_step, best_score}`` from ``<run>/val_history.csv`` (the greedy reward on
        the Val scenarios at every checkpoint) and ``<run>/best_val.json`` (the best policy; None if absent).
    """
    import csv
    folder = eval_folder(logdir, eval_id)
    if folder is None:
        return None
    run_dir = folder.parent.parent                       # <TAG>/<method>/seed<N>/evals/<folder> -> seed<N>
    steps, val = [], []
    try:
        with (run_dir / 'val_history.csv').open() as f:
            for row in csv.DictReader(f):
                try:
                    steps.append(int(float(row['env_steps'])))
                    val.append(float(row['val_M1_mean']))
                except (KeyError, TypeError, ValueError):
                    continue
    except OSError:
        return None
    if not steps:
        return None
    best_step = best_score = None
    try:
        best = json.loads((run_dir / 'best_val.json').read_text())
        best_step, best_score = int(best['step']), float(best['score'])
    except (OSError, ValueError, KeyError, TypeError):
        k = max(range(len(val)), key=val.__getitem__)    # no best_val.json: the highest Val point
        best_step, best_score = steps[k], val[k]
    return dict(steps=steps, val=val, best_step=best_step, best_score=best_score)


class Handler(SimpleHTTPRequestHandler):
    """``/``, ``/api/evals``, ``/img``. ``logdir`` is set by :func:`serve`."""
    logdir = RESULTS
    runs = None

    def log_message(self, fmt, *args):
        """No per-request log lines."""

    def reply(self, body, ctype, status=200):
        """Send a body."""
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """Dispatch GET requests."""
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path in ('/', '/index.html'):
            self.reply(PAGE.encode(), 'text/html; charset=utf-8')
        elif url.path == '/api/evals':
            self.reply(json.dumps(api_evals(self.logdir, self.runs)).encode(), 'application/json')
        elif url.path == '/api/episodes':
            values = episode_values(self.logdir, query.get('eval', [''])[0])
            if values is None:
                self.send_error(404, 'No such evaluation')
            else:
                self.reply(json.dumps(values).encode(), 'application/json')
        elif url.path == '/api/curves':
            ids = [i for i in query.get('ids', [''])[0].split(',') if i]
            self.reply(json.dumps({i: training_curve(self.logdir, i) for i in ids}).encode(), 'application/json')
        elif url.path == '/api/export':
            # Save button: box plots of every metric + comparison table + training graph -> results/<date>_<name>/media/
            # (folder name asked on the page; user 2026-12-01).
            from dycon.export import export_evals
            ids = [i for i in query.get('ids', [''])[0].split(',') if i]
            mode = query.get('boxmode', ['boxrun'])[0]
            out_dir, error = save_folder(query.get('name', [''])[0])
            if out_dir is None:
                self.send_error(409 if error == 'exists' else 400, error)
                return
            try:
                manifest = export_evals(self.logdir, ids, 'boxseed' if mode == 'boxseed' else 'boxrun', out_dir)
            except ValueError as error:
                self.send_error(400, str(error))
                return
            give_to_owner(out_dir.parent)
            self.reply(json.dumps(manifest).encode(), 'application/json')
        elif url.path == '/img':
            path = figure_path(self.logdir, query.get('eval', [''])[0], query.get('name', [''])[0])
            if path is None:
                self.send_error(404, 'No such figure')
            else:
                self.reply(path.read_bytes(), 'image/png')
        else:
            self.send_error(404)


def unknown_runs(logdir, runs):
    """The entries of ``runs`` that match no evaluation under ``logdir``."""
    ids = [e['id'] for e in find_evals(logdir, labels={})]
    return [r for r in runs or [] if not any(matches(i, [r]) for i in ids)]


def serve(port=DEFAULT_PORT, logdir=RESULTS, state_file=None, runs=None):
    """Serve on ``port`` (or the next free port) until Ctrl+C; ``runs`` limits the page to those runs."""
    from dycon.launch_dashboards import free_port
    port = free_port(int(port))
    Handler.logdir = Path(logdir)
    Handler.runs = list(runs) if runs else None
    httpd = ThreadingHTTPServer(('', port), Handler)
    url = 'http://localhost:%d' % port
    if state_file:
        import os
        Path(state_file).write_text(json.dumps(dict(url=url, pid=os.getpid(), started=time.time())) + '\n')
    n = len(find_evals(logdir, runs=runs))
    print('=' * 70)
    print('DyCon final-evaluation dashboard - %d evaluation(s)%s in %s'
          % (n, ' of run(s) ' + ' '.join(runs) if runs else '', logdir))
    print('Open in your browser:  %s' % url)
    if not n:
        print(EMPTY_HELP)
    print('=' * 70, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\nShutting down the evaluation dashboard.')
    finally:
        httpd.server_close()


def main(argv=None):
    """CLI entry point."""
    from dycon.commands import epilog
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=epilog())
    parser.add_argument('--logdir', type=Path, default=RESULTS, help='folder holding the <TAG>/ run folders (default: the results root, dycon.paths.results_root)')
    parser.add_argument('--port', type=int, default=DEFAULT_PORT, help='preferred port (next free one if busy)')
    parser.add_argument('--run', nargs='+', metavar='TAG',
                        help='only these runs: tags (e.g. T_run3) or seed ids (T_run3/dycon/seed1001), as '
                             '"python3 -B -m dycon.final_eval --list-runs" prints them; default: all evaluations')
    parser.add_argument('--state_file', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logdir = args.logdir.resolve()
    missing = unknown_runs(logdir, args.run)
    if missing:
        tags = sorted({e['tag'] for e in find_evals(logdir, labels={})})
        print('No final evaluation found for: %s\nEvaluated runs in %s: %s\n(evaluate first with '
              'bash scripts/final_eval.sh --run <TAG>)' % (' '.join(missing), logdir, ' '.join(tags) or 'none'),
              file=sys.stderr)
        return 2
    serve(args.port, logdir, args.state_file, args.run)
    return 0


# Box-plot helpers (Tukey box) shared with the training dashboard's periodic-evaluation card.
BOX_JS = r"""function quant(s, p) { const i = (s.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i); return s[lo] + (s[hi] - s[lo]) * (i - lo); }
function boxStats(v) {
  // Tukey box: Q1 / median / Q3 (linear interpolation), whiskers = furthest values within 1.5 IQR, outliers beyond
  const s = v.filter(a => a !== null && Number.isFinite(a)).sort((a, b) => a - b);
  if (!s.length) return null;
  const q1 = quant(s, 0.25), med = quant(s, 0.5), q3 = quant(s, 0.75), lf = q1 - 1.5 * (q3 - q1), hf = q3 + 1.5 * (q3 - q1);
  const inside = s.filter(a => a >= lf && a <= hf);
  return {n: s.length, q1, med, q3, lo: inside[0], hi: inside[inside.length - 1], min: s[0], max: s[s.length - 1],
          mean: s.reduce((a, b) => a + b, 0) / s.length, out: s.filter(a => a < lf || a > hf)};
}
function drawBox(x, b, c, w, pos, col) {
  // pos(value, across) -> [px, py]: the same code draws vertical (chart) and horizontal (cards) boxes
  const L = (v1, a1, v2, a2) => { const p = pos(v1, a1), q = pos(v2, a2); x.moveTo(p[0], p[1]); x.lineTo(q[0], q[1]); };
  x.fillStyle = col; x.globalAlpha = 0.4;
  for (const v of b.out) { const o = pos(v, c); x.beginPath(); x.arc(o[0], o[1], 2, 0, 7); x.fill(); }
  x.globalAlpha = 1; x.strokeStyle = col; x.lineWidth = 1.3; x.beginPath();
  L(b.lo, c, b.q1, c); L(b.q3, c, b.hi, c); L(b.lo, c - w / 4, b.lo, c + w / 4); L(b.hi, c - w / 4, b.hi, c + w / 4); x.stroke();
  const p = pos(b.q1, c - w / 2), q = pos(b.q3, c + w / 2);
  const rx = Math.min(p[0], q[0]), ry = Math.min(p[1], q[1]), rw = Math.max(1, Math.abs(q[0] - p[0])), rh = Math.max(1, Math.abs(q[1] - p[1]));
  x.globalAlpha = 0.35; x.fillRect(rx, ry, rw, rh); x.globalAlpha = 1; x.strokeRect(rx, ry, rw, rh);
  x.strokeStyle = '#f8fafc'; x.lineWidth = 2; x.beginPath(); L(b.med, c - w / 2, b.med, c + w / 2); x.stroke();
  const mp = pos(b.mean, c); x.fillStyle = '#f8fafc'; x.strokeStyle = '#0f172a'; x.lineWidth = 1; x.beginPath();
  x.moveTo(mp[0], mp[1] - 4); x.lineTo(mp[0] + 4, mp[1]); x.lineTo(mp[0], mp[1] + 4); x.lineTo(mp[0] - 4, mp[1]); x.closePath();
  x.fill(); x.stroke();
}
"""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DyCon final evaluation</title>
<style>
  /* Main colour #0098FF = RGB inverse of the training dashboard's orange #FF6700 (user request 2026-11-20). */
  :root { --bg:#0f172a; --card:#111c33; --border:#24324f; --text:#e2e8f0; --muted:#94a3b8;
          --accent:#0098FF; --accent-hover:#007ACC; --accent-soft:rgba(0,152,255,0.18);
          --good:#4ade80; --bad:#f87171; }
  * { box-sizing: border-box; }
  body { margin:0; padding:20px 24px; background:var(--bg); color:var(--text); line-height:1.45;
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
  h1 { font-size:22px; margin:0 0 4px; color:var(--accent); } h2 { font-size:15px; margin:0 0 10px; }
  .header { padding-bottom:12px; border-bottom:2px solid var(--accent); margin-bottom:6px; }
  .muted { color:var(--muted); font-size:13px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin:14px 0; }
  .row { display:flex; gap:14px; flex-wrap:wrap; align-items:center; }
  select, button { background:#0b1324; color:var(--text); border:1px solid var(--border); border-radius:6px;
                   padding:5px 8px; font-size:13px; }
  select:hover, select:focus { border-color:var(--accent); outline:none; }
  button { cursor:pointer; background:var(--accent); color:#0f172a; border-color:var(--accent); font-weight:700; }
  button:hover { background:var(--accent-hover); border-color:var(--accent-hover); }
  input[type=checkbox] { accent-color:var(--accent); }
  .group { border:1px solid var(--border); border-radius:8px; padding:8px 10px; min-width:240px; }
  .group-title { font-weight:600; font-size:13px; display:flex; gap:8px; align-items:center; }
  .seed { font-size:13px; margin-left:22px; display:flex; gap:6px; align-items:center; }
  .tag { display:inline-block; padding:0 6px; border-radius:4px; font-size:11px; background:var(--accent-soft); color:var(--accent); }
  table { border-collapse:collapse; width:100%; font-size:12.5px; }
  th, td { border-bottom:1px solid var(--border); padding:5px 8px; text-align:right; white-space:nowrap; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:600; }
  tr.grouprow td { font-weight:600; background:#0b1324; }
  .cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(min(100%,380px),1fr)); gap:14px; }
  .kv { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:5px; margin:8px 0; }
  .kv div { background:#0b1324; border-radius:6px; padding:6px 4px; text-align:center; min-width:0; }
  .kv b { display:block; font-size:15px; } .kv i { display:block; font-style:normal; font-size:12px; color:var(--text); }
  .kv span { display:block; font-size:11px; line-height:1.2; color:var(--muted); margin-top:2px; }
  .card { min-width:0; } td .muted { font-size:11px; }
  pre.empty { white-space:pre-wrap; background:#0b1324; border:1px dashed var(--border); padding:14px; border-radius:8px;
              font-size:13px; }
  canvas { width:100%; height:340px; display:block; }
  canvas.box { margin-top:8px; }
</style>
</head>
<body>
<div class="header">
<h1>DyCon final evaluation</h1>
<div class="muted" id="sub">Reads eval.json files only. Refreshes every 30 s.</div>
</div>

<div id="empty" style="display:none" class="card"><h2>Nothing evaluated yet</h2><pre class="empty" id="emptytext"></pre></div>

<div id="main" style="display:none">
  <div class="card">
    <div class="row">
      <label>Set <select id="set"></select></label>
      <label>Checkpoint <select id="ckpt"></select></label>
      <label>Mode <select id="mode"><option value="">all</option><option>A</option><option>B</option></select></label>
      <button id="all">Select all</button><button id="none">Clear</button>
      <span class="muted">Newest evaluation per seed for the chosen set / checkpoint.</span>
    </div>
    <div class="row" id="groups" style="margin-top:12px; align-items:flex-start"></div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between">
      <h2>Comparison</h2>
      <div class="row">
        <label>Metric <select id="metric"></select></label>
        <label>Box plots <select id="boxmode"><option value="boxrun">per run (scenarios pooled over seeds)</option>
          <option value="boxseed">per seed (over scenarios)</option></select></label>
        <button id="save" title="Box plots of every metric, this table and the training graph, as PNG / CSV, into results/&lt;date&gt;_&lt;folder name&gt;/media/ (asked)">Save</button>
      </div>
    </div>
    <div class="muted" id="save-status" style="text-align:right; min-height:16px"></div>
    <div>
    </div>
    <canvas id="chart"></canvas>
    <div class="muted" style="font-size:11px">Box Q1&ndash;Q3, white line median (value printed above), &#9670; mean,
      whiskers to the furthest value within 1.5 IQR, dots beyond. Mean &plusmn; std over seeds: bold rows of the table.</div>
    <div style="overflow-x:auto; margin-top:12px"><table id="table"></table></div>
    <div class="muted" style="margin-top:6px">Per seed: mean &plusmn; std over the scenarios [95 % bootstrap CI of the mean].
      Run rows (bold): mean &plusmn; std over seeds of the per-seed means. Success rate: mean of the per-scenario rates
      (pooled over all invaders in brackets).</div>
  </div>

  <div class="card">
    <h2>Training: Val reward of the selected runs</h2>
    <canvas id="curves" style="height:440px"></canvas>
    <div class="muted" style="font-size:11px">Greedy reward on the Val scenarios at every checkpoint during training
      (<code>val_history.csv</code>): per run the mean over its selected seeds (line) &plusmn; one std (band), coloured like
      its box; &#9675; the run's mean best policy (mean step and mean score of the seeds' <code>best_val.json</code>).</div>
  </div>

  <h2 style="margin-top:20px">Selected evaluations</h2>
  <div class="cards" id="cards"></div>
</div>

<script>
let DATA = null; const SEL = new Set(); let FIRST = true;
const COLORS = ['#0098FF','#f97316','#a78bfa','#4ade80','#f43f5e','#facc15','#2dd4bf','#e879f9','#94a3b8','#fb923c'];
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmt = (v, d=3) => v === null || v === undefined ? '-' : (Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(d));
const pm = m => m && m.mean !== null ? fmt(m.mean) + ' &plusmn; ' + fmt(m.std) : '-';

function current() {
  // newest evaluation per (seed folder, set, checkpoint) matching the filters. Keyed by the folder
  // (<TAG>/<method>/seed<N>), not by the run name inside eval.json: a seed merged in from another launch
  // keeps evaluations under both launch names (2026-12-01 fix; tr_AQMIX1 seeds 1007 / 1009 were counted twice).
  const set = $('set').value, ck = $('ckpt').value, mode = $('mode').value, seen = new Set(), out = [];
  for (const e of DATA.evals) {
    if (e.set !== set || e.checkpoint !== ck || (mode && e.obs_mode !== mode)) continue;
    const key = e.id.split('/evals/')[0]; if (seen.has(key)) continue; seen.add(key); out.push(e);
  }
  return out;
}
function groupKey(e) { return e.tag + ' / ' + e.label + ' (' + (e.sensing || 'mode ' + e.obs_mode) + ')'; }

function fillSelect(el, values, keep) {
  const old = el.value; el.innerHTML = values.map(v => '<option>' + esc(v) + '</option>').join('');
  if (keep && values.includes(old)) el.value = old;
}

function renderGroups(evals) {
  const groups = {};
  for (const e of evals) (groups[groupKey(e)] = groups[groupKey(e)] || []).push(e);
  $('groups').innerHTML = Object.keys(groups).sort().map(g => {
    const items = groups[g].sort((a, b) => a.seed - b.seed);
    const all = items.every(e => SEL.has(e.id));
    return '<div class="group"><label class="group-title"><input type="checkbox" data-group="' + esc(g) + '"' +
      (all ? ' checked' : '') + '>' + esc(g) + '</label>' + items.map(e =>
        '<label class="seed"><input type="checkbox" data-id="' + esc(e.id) + '"' + (SEL.has(e.id) ? ' checked' : '') +
        '> seed ' + esc(e.seed) + ' <span class="tag">step ' + (e.checkpoint_step ?? '-').toLocaleString() +
        '</span><span class="tag">' + esc((e.evaluated_local || '').replace('T', ' ')) + '</span></label>').join('') +
      '</div>';
  }).join('') || '<span class="muted">No evaluation for this set / checkpoint / mode.</span>';
  document.querySelectorAll('[data-id]').forEach(cb => cb.onchange = () => {
    cb.checked ? SEL.add(cb.dataset.id) : SEL.delete(cb.dataset.id); render(false); });
  document.querySelectorAll('[data-group]').forEach(cb => cb.onchange = () => {
    for (const e of groups[cb.dataset.group]) cb.checked ? SEL.add(e.id) : SEL.delete(e.id); render(false); });
}

function runStats(items, m) {
  const v = items.map(e => e.metrics[m].mean).filter(x => x !== null);
  if (!v.length) return {mean: null, std: null, n: 0};
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const std = v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1)) : 0;
  return {mean, std, n: v.length};
}

function renderTable(sel) {
  const ms = DATA.metrics;
  let h = '<tr><th>run / seed</th><th>mode</th><th>ckpt step</th><th>N</th>' +
          ms.map(m => '<th>' + esc(DATA.short[m]) + '</th>').join('') + '<th>evaluated</th></tr>';
  const groups = {};
  for (const e of sel) (groups[groupKey(e)] = groups[groupKey(e)] || []).push(e);
  for (const g of Object.keys(groups).sort()) {
    const items = groups[g].sort((a, b) => a.seed - b.seed);
    h += '<tr class="grouprow"><td>' + esc(g) + ' &mdash; ' + items.length + ' seed(s)</td><td>' + esc(items[0].obs_mode) +
         '</td><td></td><td></td>' + ms.map(m => '<td>' + pm(runStats(items, m)) + '</td>').join('') + '<td></td></tr>';
    for (const e of items) {
      h += '<tr><td>&nbsp;&nbsp;' + esc(e.run) + '</td><td>' + esc(e.obs_mode) + '</td><td>' +
           (e.checkpoint_step ?? '-').toLocaleString() + '</td><td>' + esc(e.episodes) + '</td>' +
           ms.map(m => { const x = e.metrics[m];
             let s = pm(x) + (x.ci95 && x.ci95[0] !== null ? ' <span class="muted">[' + fmt(x.ci95[0]) + ', ' + fmt(x.ci95[1]) + ']</span>' : '');
             if (m === 'defense_success_rate' && e.pooled && e.pooled.rate !== null) s += ' <span class="muted">(' + fmt(e.pooled.rate) + ')</span>';
             return '<td>' + s + '</td>'; }).join('') +
           '<td>' + esc((e.evaluated_local || '').replace('T', ' ')) + '</td></tr>';
    }
  }
  $('table').innerHTML = sel.length ? h : '<tr><td class="muted">Select runs above.</td></tr>';
}

// ---- per-scenario values (box plots); an eval.json never changes, so they are fetched once per evaluation ----
const EP = {}; let TOKEN = 0;
async function fetchEpisodes(ids) {
  await Promise.all(ids.filter(id => !(id in EP)).map(async id => {
    try { const r = await fetch('/api/episodes?eval=' + encodeURIComponent(id)); EP[id] = r.ok ? await r.json() : null; }
    catch (err) { EP[id] = null; } }));
}
const pooled = (ids, m) => ids.flatMap(id => (EP[id] && EP[id][m]) || []);
// ---- training curves (Val reward per checkpoint + best policy); refetched at every page refresh (runs may grow) ----
let CV = {};
async function fetchCurves(ids) {
  if (!ids.length) return;
  try { const r = await fetch('/api/curves?ids=' + encodeURIComponent(ids.join(','))); if (r.ok) Object.assign(CV, await r.json()); }
  catch (err) { /* keep what we have */ }
}
function runCurves(sel) {
  // per run (box colour group): seeds aligned on their common checkpoints -> mean / std, mean best step / score
  const groups = {};
  sel.forEach(e => { const c = CV[e.id]; if (c && c.steps.length) (groups[groupKey(e)] = groups[groupKey(e)] || []).push(c); });
  return Object.keys(groups).sort().map(g => {
    const cs = groups[g], n = Math.min(...cs.map(c => c.steps.length)), steps = cs[0].steps.slice(0, n);
    const mean = steps.map((_, k) => cs.reduce((a, c) => a + c.val[k], 0) / cs.length);
    const std = steps.map((_, k) => Math.sqrt(cs.reduce((a, c) => a + (c.val[k] - mean[k]) ** 2, 0) / Math.max(1, cs.length - 1)));
    const b = cs.filter(c => c.best_step != null && c.best_score != null);
    const best = b.length ? [b.reduce((a, c) => a + c.best_step, 0) / b.length, b.reduce((a, c) => a + c.best_score, 0) / b.length] : null;
    return {g, n: cs.length, steps, mean, std, best};
  });
}
function drawCurves(sel) {
  const [x, W, H] = canvas2d($('curves'));
  x.fillStyle = '#94a3b8'; x.font = '12px sans-serif';
  if (!sel.length) { x.fillText('Select runs above.', 20, 30); return; }
  const runs = runCurves(sel), missing = sel.filter(e => !(CV[e.id] && CV[e.id].steps.length)).length;
  if (!runs.length) { x.fillText('No training history (val_history.csv) for the selected runs.', 20, 30); return; }
  const lo0 = Math.min(...runs.flatMap(r => r.mean.map((m, k) => m - r.std[k]))), hi0 = Math.max(...runs.flatMap(r => r.mean.map((m, k) => m + r.std[k])));
  const xmax = Math.max(...runs.flatMap(r => r.steps)), span = (hi0 - lo0) || 1;
  const legendH = 20 * Math.ceil(runs.length / 2);
  const {pad, pw, y} = frame(x, W, H - legendH, lo0 - 0.04 * span, hi0 + 0.08 * span), sx = s => pad.l + pw * s / (xmax || 1);
  const Hp = H - legendH;
  x.fillStyle = '#94a3b8'; x.textAlign = 'center';                                     // x ticks in millions of steps
  for (let i = 0; i <= 6; i++) { const s = xmax * i / 6; x.fillText((s / 1e6).toFixed(1) + 'M', sx(s), Hp - pad.b + 18); }
  x.fillText('environment steps', pad.l + pw / 2, Hp - pad.b + 36); x.textAlign = 'left';
  const names = groupNames(sel);
  runs.forEach(r => {                                                                   // mean +- std band, mean line
    const col = colourOf(r.g, names);
    x.globalAlpha = 0.18; x.fillStyle = col; x.beginPath();
    r.steps.forEach((s, k) => { const px = sx(s), py = y(r.mean[k] + r.std[k]); if (k) x.lineTo(px, py); else x.moveTo(px, py); });
    for (let k = r.steps.length - 1; k >= 0; k--) x.lineTo(sx(r.steps[k]), y(r.mean[k] - r.std[k]));
    x.closePath(); x.fill(); x.globalAlpha = 1;
    x.strokeStyle = col; x.lineWidth = 2; x.beginPath();
    r.steps.forEach((s, k) => { const px = sx(s), py = y(r.mean[k]); if (k) x.lineTo(px, py); else x.moveTo(px, py); });
    x.stroke();
  });
  runs.forEach(r => { if (!r.best) return;                                              // one marker per run
    x.beginPath(); x.arc(sx(r.best[0]), y(r.best[1]), 5, 0, 2 * Math.PI);
    x.fillStyle = colourOf(r.g, names); x.fill(); x.strokeStyle = '#ffffff'; x.lineWidth = 1.5; x.stroke(); });
  x.font = '12px sans-serif';                                                           // legend: two columns
  runs.forEach((r, i) => {
    const lx = pad.l + (i % 2) * (pw / 2), ly = Hp + 4 + 20 * Math.floor(i / 2);
    x.fillStyle = colourOf(r.g, names); x.fillRect(lx, ly + 4, 18, 4);
    x.fillStyle = '#cbd5e1';
    const txt = r.g + '  (' + r.n + ' seed' + (r.n === 1 ? '' : 's') + ')';
    x.fillText(txt.length > 70 ? txt.slice(0, 69) + '…' : txt, lx + 24, ly + 10);
  });
  x.fillStyle = '#94a3b8';
  x.fillText('Val reward during training: mean ± std over seeds per run; ○ mean best policy (mean best step, mean best score)' +
             (missing ? '  · ' + missing + ' seed(s) without history' : ''), pad.l, 16);
}
/*__BOX_JS__*/

const groupNames = sel => [...new Set(sel.map(groupKey))].sort();
const colourOf = (g, names) => COLORS[Math.max(0, names.indexOf(g)) % COLORS.length];

function canvas2d(c) {
  const dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  c.width = W * dpr; c.height = H * dpr; const x = c.getContext('2d'); x.scale(dpr, dpr); x.clearRect(0, 0, W, H);
  return [x, W, H];
}
function frame(x, W, H, lo, hi) {
  // y grid + value labels; returns the plot box and the value -> pixel map
  const pad = {l: 60, r: 16, t: 26, b: 70}, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const y = v => pad.t + ph * (1 - (v - lo) / ((hi - lo) || 1));
  x.strokeStyle = '#24324f'; x.lineWidth = 1; x.fillStyle = '#94a3b8'; x.font = '12px sans-serif';
  for (let i = 0; i <= 5; i++) { const v = lo + (hi - lo) * i / 5, yy = y(v);
    x.beginPath(); x.moveTo(pad.l, yy); x.lineTo(W - pad.r, yy); x.stroke(); x.fillText(fmt(v, 2), 6, yy + 4); }
  return {pad, pw, y};
}
function xLabel(x, cx, H, pad, text, bw, sub) {
  // flat and centred when it fits its column (sub on a 2nd line), else rotated and shortened
  x.save(); x.fillStyle = '#94a3b8'; x.font = '12px sans-serif';
  if (Math.max(x.measureText(text).width, sub ? x.measureText(sub).width : 0) <= bw - 8) {
    x.textAlign = 'center'; x.fillText(text, cx, H - pad.b + 20); if (sub) x.fillText(sub, cx, H - pad.b + 36);
  } else {
    x.translate(cx, H - pad.b + 12); x.rotate(-0.35); x.textAlign = 'right';   // no sub line: it would not fit
    x.fillText(text.length > 26 ? text.slice(0, 25) + '…' : text, 0, 0);
  }
  x.restore();
}

function renderChart(sel) {
  const [x, W, H] = canvas2d($('chart')), m = $('metric').value, mode = $('boxmode').value;
  x.fillStyle = '#94a3b8'; x.font = '12px sans-serif';
  if (!sel.length) { x.fillText('Select runs above.', 20, 30); return; }
  drawBoxes(sel, x, W, H, m, mode);
}

function drawBoxes(sel, x, W, H, m, mode) {
  if (sel.some(e => !(e.id in EP))) { x.fillText('Loading the per-scenario values…', 20, 30); return; }
  let boxes;
  if (mode === 'boxseed') boxes = sel.slice().sort((a, b) => groupKey(a).localeCompare(groupKey(b)) || a.seed - b.seed)
      .map(e => ({label: e.tag + ' s' + e.seed, g: groupKey(e), b: boxStats(pooled([e.id], m))}));
  else { const groups = {}; for (const e of sel) (groups[groupKey(e)] = groups[groupKey(e)] || []).push(e);
    boxes = Object.keys(groups).sort().map(g => ({label: g, g, b: boxStats(pooled(groups[g].map(e => e.id), m))})); }
  boxes = boxes.filter(o => o.b);
  if (!boxes.length) { x.fillText('No per-scenario values for this metric (evaluations made before 2026-11-18?).', 20, 30); return; }
  const names = groupNames(sel), lo0 = Math.min(...boxes.map(o => o.b.min)), hi0 = Math.max(...boxes.map(o => o.b.max));
  const span = (hi0 - lo0) || 1, {pad, pw, y} = frame(x, W, H, lo0 - 0.04 * span, hi0 + 0.08 * span), bw = pw / boxes.length;
  boxes.forEach((o, i) => {
    const cx = pad.l + bw * (i + 0.5), w = Math.min(60, bw * 0.55);
    drawBox(x, o.b, cx, w, (v, a) => [a, y(v)], colourOf(o.g, names));
    x.fillStyle = '#e2e8f0'; x.font = '12px sans-serif'; x.textAlign = 'center';
    x.fillText(fmt(o.b.med, 2), cx, y(o.b.max) - 6); x.textAlign = 'left';
    xLabel(x, cx, H, pad, o.label, bw, 'n = ' + o.b.n + ' scenarios');
  });
  x.fillStyle = '#e2e8f0'; x.font = '13px sans-serif';
  x.fillText(DATA.labels[m] + (mode === 'boxrun' ? '  (scenarios pooled over the seeds; label: median)' : '  (over the scenarios; label: median)'), pad.l, 16);
}

function drawCardBoxes(cv, e, col) {
  const [x, W] = canvas2d(cv), lw = 124, x1 = W - 14, rh = 40, vals = EP[e.id];
  DATA.metrics.forEach((m, i) => {
    const c = 12 + i * rh;
    x.textAlign = 'left'; x.fillStyle = '#e2e8f0'; x.font = '12px sans-serif'; x.fillText(DATA.short[m], 0, c + 2);
    const b = vals ? boxStats(vals[m] || []) : null;
    x.fillStyle = '#94a3b8'; x.font = '11px sans-serif';
    if (!b) { x.fillText(vals === undefined ? 'loading…' : 'no per-scenario values', lw, c + 4); return; }
    x.fillText('median ' + fmt(b.med, 2), 0, c + 16);
    const span = (b.max - b.min) || 1, lo = b.min - 0.03 * span, hi = b.max + 0.03 * span;
    const sx = v => lw + (x1 - lw) * (v - lo) / (hi - lo);
    x.strokeStyle = '#24324f'; x.lineWidth = 1; x.beginPath(); x.moveTo(lw, c + 12); x.lineTo(x1, c + 12); x.stroke();
    x.textAlign = 'left'; x.fillText(fmt(b.min, 2), sx(b.min), c + 24);
    x.textAlign = 'right'; x.fillText(fmt(b.max, 2), sx(b.max), c + 24); x.textAlign = 'left';
    drawBox(x, b, c, 14, (v, a) => [sx(v), a], col);
  });
}
function drawCards(sel) {
  const names = groupNames(sel), byId = Object.fromEntries(sel.map(e => [e.id, e]));
  document.querySelectorAll('canvas[data-box]').forEach(cv => { const e = byId[cv.dataset.box];
    if (e) drawCardBoxes(cv, e, colourOf(groupKey(e), names)); });
}

function renderCards(sel) {
  $('cards').innerHTML = sel.slice().sort((a, b) => groupKey(a).localeCompare(groupKey(b)) || a.seed - b.seed).map(e =>
    '<div class="card" style="margin:0"><h2>' + esc(e.run) + '</h2><div class="muted">' + esc(e.label) +
    ' &middot; set ' + esc(e.set) + ' &middot; mode <b>' + esc(e.obs_mode) + '</b> &middot; checkpoint ' + esc(e.checkpoint) +
    ' (step ' + (e.checkpoint_step ?? '-').toLocaleString() + ') &middot; N ' + esc(e.episodes) +
    '<br>evaluated ' + esc((e.evaluated_local || '').replace('T', ' ')) + '</div><div class="kv">' +
    DATA.card_metrics.map(m => '<div><b>' + fmt(e.metrics[m].mean, 2) + '</b><i>&plusmn; ' + fmt(e.metrics[m].std, 2) +
      '</i><span>' + esc(DATA.short[m]) + '</span></div>').join('') + '</div>' +
    '<canvas class="box" data-box="' + esc(e.id) + '" style="height:' + (DATA.metrics.length * 40 + 2) + 'px"></canvas>' +
    '<div class="muted" style="font-size:11px">Box plots over the scenarios (each metric on its own scale): box Q1&ndash;Q3, ' +
    'white line median, &#9670; mean, whiskers 1.5 IQR, dots beyond.</div></div>').join('');
  drawCards(sel);
}

async function saveSelection() {
  const sel = current().filter(e => SEL.has(e.id)), st = $('save-status');
  if (!sel.length) { st.textContent = 'Select runs above.'; return; }
  const d = new Date(), p2 = v => String(v).padStart(2, '0');
  const def = 'eval_' + d.getFullYear() + p2(d.getMonth() + 1) + p2(d.getDate()) + '_' + p2(d.getHours()) + p2(d.getMinutes()) + p2(d.getSeconds());
  const name = (window.prompt('Folder name for the saved figures (results/<date>_<name>/media/):', def) || '').trim();
  if (!name) { st.textContent = 'Save cancelled.'; return; }
  if (!/^[A-Za-z0-9._-]{1,80}$/.test(name) || name === '.' || name === '..') {
    st.textContent = 'Invalid folder name: use letters, digits, . _ - (no spaces or slashes).'; return; }
  st.textContent = 'Saving ' + sel.length + ' evaluation(s) to results/<date>_' + name + '/media/ ...';
  const r = await fetch('/api/export?ids=' + encodeURIComponent(sel.map(e => e.id).join(',')) + '&boxmode=' + $('boxmode').value +
                        '&name=' + encodeURIComponent(name));
  if (r.status === 409) { st.textContent = 'results/<date>_' + name + '/ already exists: choose another name.'; return; }
  if (!r.ok) { st.textContent = 'Error ' + r.status; return; }
  const m = await r.json();
  st.textContent = 'Saved ' + m.files.length + ' files to results/<date>_' + name + '/media/';
}

function render(rebuild) {
  const evals = current();
  const ids = new Set(evals.map(e => e.id));
  for (const id of [...SEL]) if (!ids.has(id)) SEL.delete(id);
  if (FIRST || (rebuild && !SEL.size)) {            // default / after a filter change: the newest launch, all seeds
    if (DATA.runs && DATA.runs.length) evals.forEach(e => SEL.add(e.id));     // --run: everything shown
    else { const newest = evals[0]; if (newest) evals.filter(e => e.tag === newest.tag).forEach(e => SEL.add(e.id)); }
    FIRST = false;
  }
  renderGroups(evals);
  const sel = evals.filter(e => SEL.has(e.id));
  renderTable(sel); renderChart(sel); drawCurves(sel); renderCards(sel);
  const token = ++TOKEN;                            // box plots: redraw once the per-scenario values are in
  fetchEpisodes(sel.map(e => e.id)).then(() => { if (token === TOKEN) { renderChart(sel); drawCards(sel); } });
  fetchCurves(sel.map(e => e.id)).then(() => { if (token === TOKEN) drawCurves(sel); });
}

async function load(fromFilter) {
  const r = await fetch('/api/evals'); DATA = await r.json();
  $('sub').textContent = DATA.evals.length + ' evaluation(s)' + (DATA.runs && DATA.runs.length ? ' of run(s) ' + DATA.runs.join(', ') : '') + ' in ' + DATA.logdir + '. Reads eval.json files only; refreshes every 30 s.';
  if (!DATA.evals.length) { $('empty').style.display = ''; $('main').style.display = 'none';
    $('emptytext').textContent = DATA.empty_help; return; }
  $('empty').style.display = 'none'; $('main').style.display = '';
  const sets = DATA.sets.slice().sort((a, b) => (a === 'S5' ? -1 : b === 'S5' ? 1 : a.localeCompare(b)));
  fillSelect($('set'), sets, true);
  const cks = [...new Set(DATA.evals.filter(e => e.set === $('set').value).map(e => e.checkpoint))]
    .sort((a, b) => (a === 'best' ? -1 : b === 'best' ? 1 : a.localeCompare(b)));
  fillSelect($('ckpt'), cks, true);
  if (!$('metric').options.length) $('metric').innerHTML = DATA.metrics.map(m => '<option value="' + m + '">' + esc(DATA.labels[m]) + '</option>').join('');
  render(fromFilter);
}
['set', 'ckpt', 'mode'].forEach(id => $(id).onchange = () => { if (id === 'set') load(true); else render(true); });
['metric', 'boxmode'].forEach(id => $(id).onchange = () => render(false));
$('all').onclick = () => { current().forEach(e => SEL.add(e.id)); render(false); };
$('none').onclick = () => { SEL.clear(); render(false); };
$('save').onclick = saveSelection;
window.onresize = () => DATA && render(false);
load(true); setInterval(() => load(false), 30000);
</script>
</body>
</html>
"""
PAGE = PAGE.replace('/*__BOX_JS__*/', BOX_JS)


if __name__ == '__main__':
    raise SystemExit(main())
