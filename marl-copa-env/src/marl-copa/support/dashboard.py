"""Live web dashboard and scenario visualizer for MARL training runs."""
# Two roles live in this module:
#   1. A small HTTP server (``python -m support.dashboard --experiment DIR``)
#      that serves a single page with training curves and the three scenario
#      GIFs of the selected run.
#   2. Rendering helpers used by the live renderer process (live_render.py):
#      a headless PIL drawing of the MPE world, one greedy rollout, and GIF
#      writing.
#
# Files read from the experiment directory:
#   runs/<method>/seed<N>/metrics.csv     reward curves (the chart)
#   runs/<method>/seed<N>/runtime.json    steps / status / last checkpoint
#   processes.json                        overall queue progress
#   dashboard/<run>/status.json           latest render id, steps, durations
#   dashboard/<run>/scenario_<name>.gif   latest GIF per scenario (plays once)
# dashboard/<run>/history/ holds the archived GIFs and is not served.
import argparse
import csv
import json
import os
import re
import sys
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, unquote

ROOT = Path(__file__).resolve().parents[1]
# Project root (parent of the support/ package).


# The complete single-page front end (HTML + CSS + JavaScript), served at "/".
# The string is deliberately kept free of documentation edits; this is how it works:
#
# Layout: header with the experiment name and a run selector, a status table,
# a Chart.js line chart of the reward curves (loaded from a CDN; the page still
# works without it), and one card per scenario with an <img>, a placeholder
# text, an error box and a footer showing the displayed step.
#
# Polling: fetchData() refreshes the status table and chart every 4 s
# (/api/metrics + /api/status); fetchScenarios() polls /api/status every 1 s
# for the GIF player only.
#
# Run selection: the newest run (by status.json update time) is shown unless
# the user explicitly picks another run in the selector.
#
# GIF player (state per scenario in PLAYER[s]):
#   * When status reports a render_id newer than anything shown, requested or
#     pending, loadRender() downloads that GIF as a Blob (object URL), so the
#     swap later is instantaneous and starts the GIF from its first frame.
#   * playWhenDone() swaps the pending GIF in only after the currently shown
#     GIF has finished playing: endsAt = load time + durations_ms[s]. If a
#     newer render arrives meanwhile, it replaces the pending one, so the next
#     GIF shown is always the newest available.
#   * The live GIFs carry no loop flag, so a finished GIF stays on its last
#     frame until the next render arrives; nothing is replayed.
#   * Changing the selected run resets the player of every scenario.
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MARL Training &amp; Scenario Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #0f172a;
      --card-bg: #1e293b;
      --card-border: #334155;
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0284c7;
      --success: #22c55e;
      --warn: #eab308;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 24px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 20px;
      border-bottom: 1px solid var(--card-border);
      margin-bottom: 24px;
      flex-wrap: wrap;
      gap: 16px;
    }
    .header-title h1 { font-size: 24px; font-weight: 700; color: var(--text); }
    .header-title p { color: var(--text-muted); font-size: 14px; }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 4px 10px;
      border-radius: 9999px;
      font-size: 12px;
      font-weight: 600;
      background: rgba(34, 197, 94, 0.2);
      color: var(--success);
      border: 1px solid rgba(34, 197, 94, 0.4);
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 2fr 1fr;
      gap: 24px;
      margin-bottom: 24px;
    }
    @media (max-width: 900px) {
      .grid-2 { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 20px;
      box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .card-title {
      font-size: 16px;
      font-weight: 600;
      margin-bottom: 16px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .metrics-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }
    .metrics-table th, .metrics-table td {
      padding: 10px 12px;
      text-align: left;
      border-bottom: 1px solid var(--card-border);
    }
    .metrics-table th { color: var(--text-muted); font-weight: 500; }
    .chart-container { position: relative; height: 320px; width: 100%; }
    .scenarios-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 20px;
      margin-top: 24px;
    }
    .scenario-card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .scenario-header {
      padding: 14px 16px;
      border-bottom: 1px solid var(--card-border);
      background: rgba(15, 23, 42, 0.5);
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .scenario-header h3 { font-size: 15px; font-weight: 600; }
    .scenario-preview {
      aspect-ratio: 1;
      width: 100%;
      background: #000;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }
    .scenario-preview img {
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .scenario-placeholder {
      color: var(--text-muted);
      font-size: 13px;
      text-align: center;
      padding: 24px;
    }
    .scenario-footer {
      padding: 12px 16px;
      font-size: 12px;
      color: var(--text-muted);
      border-top: 1px solid var(--card-border);
      display: flex;
      justify-content: space-between;
    }
    .btn {
      background: var(--accent);
      color: #0f172a;
      border: none;
      padding: 6px 14px;
      border-radius: 6px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s;
    }
    .btn:hover { background: var(--accent-hover); }
    .run-picker { font-size: 13px; color: var(--text-muted); display: flex; align-items: center; gap: 8px; }
    .run-picker select {
      background: var(--card-bg);
      color: var(--text);
      border: 1px solid var(--card-border);
      border-radius: 6px;
      padding: 4px 8px;
      font-size: 13px;
    }
    .scenario-error {
      margin: 0;
      padding: 10px 16px;
      font-size: 11px;
      color: #fca5a5;
      background: rgba(239, 68, 68, 0.12);
      border-top: 1px solid rgba(239, 68, 68, 0.4);
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 120px;
      overflow: auto;
    }
    [hidden] { display: none !important; }
  </style>
</head>
<body>
  <div class="header">
    <div class="header-title">
      <h1>MARL Training &amp; Scenario Dashboard</h1>
      <p id="exp-name">Experiment: Loading...</p>
    </div>
    <div style="display: flex; align-items: center; gap: 12px;">
      <span class="badge" id="status-badge">CONNECTED</span>
      <button class="btn" onclick="fetchData()">Refresh Now</button>
    </div>
  </div>

  <div class="grid-2">
    <!-- Live Reward Chart -->
    <div class="card">
      <div class="card-title">
        <span>Training Learning Curves</span>
        <span style="font-size: 12px; color: var(--text-muted);">Reward per Environment Step</span>
      </div>
      <div class="chart-container">
        <canvas id="rewardChart"></canvas>
      </div>
    </div>

    <!-- Active Jobs & ETA -->
    <div class="card">
      <div class="card-title">Training Execution Status</div>
      <table class="metrics-table">
        <tbody id="status-rows">
          <tr><th>Status</th><td>Loading...</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <!-- Scenario Live Visualizations -->
  <div class="card-title" style="margin-top: 32px; flex-wrap: wrap; gap: 12px;">
    <span>Live Scenario Visualizations (Updated at each checkpoint)</span>
    <label class="run-picker">Run
      <select id="run-select"><option value="">No renders yet</option></select>
    </label>
  </div>
  <div class="scenarios-grid">
    <div class="scenario-card">
      <div class="scenario-header">
        <h3>Training Distribution (2-4 Agents)</h3>
        <span class="badge" style="font-size: 11px;">Scenario 1</span>
      </div>
      <div class="scenario-preview">
        <img id="img-training_distribution" alt="Training Distribution (2-4 Agents)" hidden>
        <div class="scenario-placeholder" id="ph-training_distribution">Waiting for the first render...</div>
      </div>
      <pre class="scenario-error" id="err-training_distribution" hidden></pre>
      <div class="scenario-footer">
        <span>MPE 84 Dynamic Composition</span>
        <span id="ts-training_distribution">Waiting for render...</span>
      </div>
    </div>

    <div class="scenario-card">
      <div class="scenario-header">
        <h3>Five Agents Generalization</h3>
        <span class="badge" style="font-size: 11px;">Scenario 2</span>
      </div>
      <div class="scenario-preview">
        <img id="img-five_agents" alt="Five Agents Generalization" hidden>
        <div class="scenario-placeholder" id="ph-five_agents">Waiting for the first render...</div>
      </div>
      <pre class="scenario-error" id="err-five_agents" hidden></pre>
      <div class="scenario-footer">
        <span>5 Agents (Zero-shot scalability)</span>
        <span id="ts-five_agents">Waiting for render...</span>
      </div>
    </div>

    <div class="scenario-card">
      <div class="scenario-header">
        <h3>Six Agents Generalization</h3>
        <span class="badge" style="font-size: 11px;">Scenario 3</span>
      </div>
      <div class="scenario-preview">
        <img id="img-six_agents" alt="Six Agents Generalization" hidden>
        <div class="scenario-placeholder" id="ph-six_agents">Waiting for the first render...</div>
      </div>
      <pre class="scenario-error" id="err-six_agents" hidden></pre>
      <div class="scenario-footer">
        <span>6 Agents (Full team scale)</span>
        <span id="ts-six_agents">Waiting for render...</span>
      </div>
    </div>
  </div>

  <script>
    let chart = null;

    const SCENARIOS = ['training_distribution', 'five_agents', 'six_agents'];
    let selectedRun = null;   // run currently shown
    let userPicked = false;   // true once the user chose a run explicitly

    const PLAYER = {};
    SCENARIOS.forEach(s => {
      PLAYER[s] = { run: null, shownId: -1, requested: -1, pending: null, url: null, endsAt: 0, timer: null };
    });

    document.addEventListener('DOMContentLoaded', () => {
      document.getElementById('run-select').addEventListener('change', ev => {
        selectedRun = ev.target.value || null;
        userPicked = true;
        fetchData();
      });
      SCENARIOS.forEach(s => {
        document.getElementById('img-' + s).addEventListener('error', ev => {
          if (!ev.target.getAttribute('src')) return;
          ev.target.hidden = true;
          PLAYER[s].endsAt = 0;
          showPlaceholder(s, 'GIF could not be loaded.');
          playWhenDone(s);
        });
      });
    });

    function showPlaceholder(s, text) {
      const ph = document.getElementById('ph-' + s);
      ph.textContent = text;
      ph.hidden = false;
    }

    function resetPlayer(s, runName) {
      const p = PLAYER[s];
      clearTimeout(p.timer);
      if (p.url) URL.revokeObjectURL(p.url);
      if (p.pending) URL.revokeObjectURL(p.pending.url);
      Object.assign(p, { run: runName, shownId: -1, requested: -1, pending: null, url: null, endsAt: 0, timer: null });
      const img = document.getElementById('img-' + s);
      img.hidden = true;
      img.removeAttribute('src');
    }

    function playWhenDone(s) {
      const p = PLAYER[s];
      clearTimeout(p.timer);
      if (!p.pending || !isFinite(p.endsAt)) return;
      const wait = p.endsAt - Date.now();
      if (wait > 0) {
        p.timer = setTimeout(() => playWhenDone(s), wait);
        return;
      }
      const next = p.pending;
      p.pending = null;
      if (p.url) URL.revokeObjectURL(p.url);
      p.url = next.url;
      p.shownId = next.id;
      p.endsAt = Infinity;
      const img = document.getElementById('img-' + s);
      img.onload = () => {
        p.endsAt = Date.now() + (next.durationMs || 0);
        playWhenDone(s);
      };
      img.src = next.url;
      img.hidden = false;
      document.getElementById('ph-' + s).hidden = true;
      document.getElementById('ts-' + s).textContent = 'Showing step ' + Number(next.step).toLocaleString();
    }

    async function loadRender(s, run, id) {
      const p = PLAYER[s];
      p.requested = id;
      try {
        const res = await fetch('/media/' + encodeURIComponent(run.name) + '/scenario_' + s + '.gif?v=' + id);
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const blob = await res.blob();
        if (p.run !== run.name) return;
        if (p.pending) URL.revokeObjectURL(p.pending.url);
        p.pending = { url: URL.createObjectURL(blob), id: id,
                      durationMs: (run.durations_ms || {})[s], step: run.scenario_updates[s] };
        playWhenDone(s);
      } catch (err) {
        p.requested = -1;
        if (p.shownId < 0) showPlaceholder(s, 'GIF could not be loaded.');
      }
    }

    function updateRunSelect(runs) {
      const sel = document.getElementById('run-select');
      const names = runs.map(r => r.name);
      const signature = names.join('|');
      if (sel.dataset.names !== signature) {
        sel.innerHTML = '';
        if (!names.length) {
          sel.add(new Option('No renders yet', ''));
        }
        names.forEach(n => sel.add(new Option(n, n)));
        sel.dataset.names = signature;
      }
      if (!userPicked || !names.includes(selectedRun)) {
        selectedRun = names[0] || null;   // newest run first
        userPicked = false;
      }
      sel.value = selectedRun || '';
    }

    function updateScenarios(status) {
      const runs = status.runs || [];
      updateRunSelect(runs);
      const run = runs.find(r => r.name === selectedRun);
      SCENARIOS.forEach(s => {
        const p = PLAYER[s];
        const errBox = document.getElementById('err-' + s);
        const ts = document.getElementById('ts-' + s);
        const step = run && run.scenario_updates ? run.scenario_updates[s] : undefined;
        const err = run && run.errors ? run.errors[s] : undefined;
        const runName = run ? run.name : null;
        if (p.run !== runName) resetPlayer(s, runName);

        if (err) {
          errBox.textContent = 'Render failed: ' + err;
          errBox.hidden = false;
        } else {
          errBox.hidden = true;
        }

        if (step !== undefined && step !== null) {
          const id = run.render_id || 0;
          const known = Math.max(p.shownId, p.pending ? p.pending.id : -1, p.requested);
          if (id > known) loadRender(s, run, id);
          if (p.shownId < 0) {
            showPlaceholder(s, 'Loading render...');
            ts.textContent = 'Latest render at step ' + Number(step).toLocaleString();
          }
        } else {
          showPlaceholder(s, err ? 'No GIF rendered for this scenario yet.'
                                 : (run ? 'Waiting for render...' : 'Waiting for the first render...'));
          ts.textContent = err ? 'Render failed' : 'Waiting for render...';
        }
      });
    }

    function initChart() {
      const ctx = document.getElementById('rewardChart').getContext('2d');
      chart = new Chart(ctx, {
        type: 'line',
        data: { datasets: [] },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: false,
          scales: {
            x: {
              type: 'linear',
              title: { display: true, text: 'Environment Steps', color: '#94a3b8' },
              grid: { color: 'rgba(255,255,255,0.06)' },
              ticks: { color: '#94a3b8' }
            },
            y: {
              title: { display: true, text: 'Team Return', color: '#94a3b8' },
              grid: { color: 'rgba(255,255,255,0.06)' },
              ticks: { color: '#94a3b8' }
            }
          },
          plugins: {
            legend: { labels: { color: '#f8fafc' } }
          }
        }
      });
    }

    const COLORS = ['#38bdf8', '#22c55e', '#f59e0b', '#ec4899', '#a855f7'];

    async function fetchScenarios() {
      try {
        const res = await fetch('/api/status');
        updateScenarios(await res.json());
      } catch (err) {
        console.error('Failed to fetch scenario status:', err);
      }
    }

    async function fetchData() {
      try {
        const [metricsRes, statusRes] = await Promise.all([
          fetch('/api/metrics'),
          fetch('/api/status')
        ]);
        const metrics = await metricsRes.json();
        const status = await statusRes.json();

        // Scenarios first, so a chart problem can never hide the GIFs.
        updateScenarios(status);

        // Update Header & Status Table
        document.getElementById('exp-name').textContent = 'Experiment: ' + (status.experiment || 'Unknown');
        const rows = document.getElementById('status-rows');
        rows.innerHTML = `
          <tr><th>Overall Status</th><td><strong>${status.overall_status || 'RUNNING'}</strong></td></tr>
          <tr><th>Environment Steps</th><td>${status.total_steps ? status.total_steps.toLocaleString() : '0'}</td></tr>
          <tr><th>Active Method(s)</th><td>${status.active_methods || 'consensus'}</td></tr>
          <tr><th>Speed</th><td>${status.speed ? status.speed.toFixed(1) + ' steps/s' : 'Measuring...'}</td></tr>
          <tr><th>ETA</th><td>${status.eta || 'Calculating...'}</td></tr>
          <tr><th>Last Checkpoint</th><td>${status.last_checkpoint || 'In progress'}</td></tr>
        `;

        // Update Chart
        if (metrics.curves && chart) {
          const datasets = [];
          let colorIdx = 0;
          for (const [tag, points] of Object.entries(metrics.curves)) {
            datasets.push({
              label: tag,
              data: points.map(p => ({ x: p[0], y: p[1] })),
              borderColor: COLORS[colorIdx % COLORS.length],
              backgroundColor: 'transparent',
              borderWidth: 2,
              pointRadius: points.length > 50 ? 0 : 2
            });
            colorIdx++;
          }
          chart.data.datasets = datasets;
          chart.update();
        }

      } catch (err) {
        console.error('Failed to fetch dashboard data:', err);
      }
    }

    window.onload = () => {
      try {
        initChart();
      } catch (err) {
        // Chart.js comes from a CDN; scenario GIFs must still work offline.
        console.error('Chart unavailable:', err);
      }
      fetchData();
      setInterval(fetchData, 4000); // Auto-refresh every 4 seconds
      setInterval(fetchScenarios, 1000);
    };
  </script>
</body>
</html>
"""


class DashboardHandler(SimpleHTTPRequestHandler):
    """HTTP handler for the dashboard page, its JSON API and the scenario GIFs.

    Routes:
        ``/``             the page (DASHBOARD_HTML)
        ``/api/metrics``  ``{"curves": {"<method>/seed<N>": [[step, reward], ...]}}``
        ``/api/status``   overall progress plus per-run render status
        ``/media/<run>/<file>.gif``  a GIF directly inside dashboard/<run>/
    """
    experiment_dir = None
    # Set by run_dashboard() before the server starts (class-wide configuration).

    def do_GET(self):
        """Answer GET requests for the routes listed in the class docstring."""
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ('/', '/index.html'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode('utf-8'))
            return

        elif path == '/api/metrics':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            curves = self.get_curves()
            self.wfile.write(json.dumps({'curves': curves}).encode('utf-8'))
            return

        elif path == '/api/status':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            status = self.get_status()
            self.wfile.write(json.dumps(status).encode('utf-8'))
            return

        elif path.startswith('/media/'):
            parts = [unquote(part) for part in path[len('/media/'):].split('/')]
            # Only plain file names directly inside dashboard/<run>/ are served:
            # basename() plus the parent check block any path traversal.
            target = None
            if len(parts) == 2 and all(parts) and parts[1].endswith('.gif'):
                root = (Path(self.experiment_dir) / 'dashboard').resolve()
                candidate = (root / os.path.basename(parts[0]) / os.path.basename(parts[1])).resolve()
                if candidate.parent.parent == root and candidate.is_file():
                    target = candidate
            if target is None:
                self.send_error(404, 'Scenario media not yet rendered')
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', 'image/gif')
            self.send_header('Content-Length', str(len(data)))
            # Always re-read: the same URL is rewritten by every new render.
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)
            return

        return super().do_GET()

    def get_curves(self):
        """Collect the reward curve of every run for the chart.

        Returns:
            Mapping "<method>/seed<N>" -> list of ``[env_steps, reward]``.
        """
        exp = Path(self.experiment_dir)
        curves = {}
        # 1. Search for metrics.csv in runs
        for metrics_file in exp.glob('runs/**/metrics.csv'):
            method_seed = metrics_file.parent.relative_to(exp / 'runs')
            tag_name = str(method_seed)
            points = []
            try:
                with metrics_file.open() as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if row.get('tag') == 'reward':
                            points.append([int(row['env_steps']), float(row['value'])])
            except Exception:
                continue
            if points:
                curves[tag_name] = points

        # 2. Also check direct experiment console or root metrics
        if not curves:
            for metrics_file in exp.glob('**/metrics.csv'):
                try:
                    with metrics_file.open() as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            if row.get('tag') == 'reward':
                                curves.setdefault(row.get('tag'), []).append(
                                    [int(row['env_steps']), float(row['value'])])
                except Exception:
                    continue
        return curves

    def get_status(self):
        """Summarise the experiment for the status table and the GIF player.

        Returns:
            Dict with overall status, total steps, active methods, speed, ETA,
            last checkpoint time and ``runs`` (see :func:`read_dashboard_runs`).
        """
        exp = Path(self.experiment_dir)
        info = {
            'experiment': exp.name,
            'overall_status': 'RUNNING',
            'total_steps': 0,
            'active_methods': '',
            'speed': 0.0,
            'eta': 'Calculating...',
            'last_checkpoint': 'None',
            'scenario_updates': {}
        }

        # Check processes.json
        proc_file = exp / 'processes.json'
        if proc_file.exists():
            try:
                pdata = json.loads(proc_file.read_text())
                if 'progress' in pdata:
                    prog = pdata['progress']
                    info['total_steps'] = prog.get('environment_steps', 0)
                    info['speed'] = prog.get('steps_per_second', 0.0)
                    info['eta'] = prog.get('eta_formatted', 'In progress')
                if 'jobs' in pdata:
                    methods = set(j.get('condition') for j in pdata['jobs'] if 'condition' in j)
                    info['active_methods'] = ', '.join(methods)
            except Exception:
                pass

        # Check completed or runtime status
        for rt in exp.glob('runs/**/runtime.json'):
            try:
                rdata = json.loads(rt.read_text())
                if rdata.get('environment_steps', 0) > info['total_steps']:
                    info['total_steps'] = rdata.get('environment_steps')
                if 'last_checkpoint_at' in rdata:
                    info['last_checkpoint'] = rdata['last_checkpoint_at']
                if rdata.get('status') == 'completed':
                    info['overall_status'] = 'COMPLETED'
            except Exception:
                pass

        # Per-run scenario renders: dashboard/<method>-seed<N>/status.json
        info['runs'] = read_dashboard_runs(exp / 'dashboard')

        return info


def render_mpe_pil_frame(env, width=700, height=700):
    """Draw exact MPE state onto a 700x700 RGB image using pure PIL (100% headless)."""
    # Coordinates: the MPE world spans [-1, 1] x [-1, 1]; y points up.
    # Drawn in order: walls, translucent observation ranges of living agents,
    # then entities (agents with a dark outline; a white dot marks an agent
    # carrying a resource; landmarks/resources/invader as solid circles).
    #
    # Args:
    #     env: A single (unwrapped) MPE84 environment.
    #     width, height: Image size in pixels.
    #
    # Returns:
    #     A PIL RGB image.
    from PIL import Image, ImageDraw
    world = env.world
    img = Image.new('RGBA', (width, height), (153, 153, 153, 255))
    draw = ImageDraw.Draw(img, 'RGBA')
    scale = width / 2.0

    def to_px(x, y):
        """Convert world coordinates to pixel coordinates (origin top-left)."""
        return int((x + 1.0) / 2.0 * width), int((1.0 - y) / 2.0 * height)

    for wall in getattr(world, 'walls', []):
        corners = ((wall.axis_pos - 0.5 * wall.width, wall.endpoints[0]),
                   (wall.axis_pos - 0.5 * wall.width, wall.endpoints[1]),
                   (wall.axis_pos + 0.5 * wall.width, wall.endpoints[1]),
                   (wall.axis_pos + 0.5 * wall.width, wall.endpoints[0]))
        if wall.orient == 'H':
            corners = tuple(c[::-1] for c in corners)
        pts = [to_px(cx, cy) for cx, cy in corners]
        w_rgb = tuple(int(c * 255) for c in wall.color[:3])
        draw.polygon(pts, fill=w_rgb + (255,))

    obs_range = getattr(world, 'observable_range', 0.2)
    r_obs_px = int(obs_range * scale)
    for agent in getattr(world, 'agents', []):
        if getattr(agent, 'alive', True):
            px, py = to_px(agent.state.p_pos[0], agent.state.p_pos[1])
            draw.ellipse([px - r_obs_px, py - r_obs_px, px + r_obs_px, py + r_obs_px],
                         fill=(255, 255, 255, 60), outline=(255, 255, 255, 140))

    for entity in getattr(world, 'entities', []):
        px, py = to_px(entity.state.p_pos[0], entity.state.p_pos[1])
        r_px = max(3, int(entity.size * scale))
        color_rgb = tuple(int(c * 255) for c in entity.color[:3])
        if 'agent' in entity.name:
            alpha = 220 if getattr(entity, 'hold', 0) > 0 else 160
            draw.ellipse([px - r_px, py - r_px, px + r_px, py + r_px],
                         fill=color_rgb + (alpha,), outline=(30, 30, 30, 255), width=2)
            if getattr(entity, 'hold', 0) > 0:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255, 255))
        else:
            draw.ellipse([px - r_px, py - r_px, px + r_px, py + r_px],
                         fill=color_rgb + (255,), outline=(20, 20, 20, 255), width=2)

    return img.convert('RGB')


# The three dashboard scenarios: (name, module, factory function). The modules
# are imported from the experiment's frozen author source at render time.
SCENARIOS = (
    ('training_distribution', 'environment.mpe84', 'make_env'),
    ('five_agents', 'environment.mpe84_5', 'make_env_5'),
    ('six_agents', 'environment.mpe84_6', 'make_env_6'),
)


def run_directory_name(run_name):
    """Filesystem- and URL-safe directory name for a method/seed run."""
    return re.sub(r'[^A-Za-z0-9_.+-]', '_', str(run_name)) or 'run'


def read_dashboard_runs(dashboard_dir):
    """Collect every run's render status, newest first."""
    # Each entry: name, scenario_updates (step per scenario), rendered_at,
    # errors, render_id (increases with every published render), durations_ms
    # (GIF length per scenario), updated_at and updated_epoch.
    runs = []
    for status_file in Path(dashboard_dir).glob('*/status.json'):
        try:
            data = json.loads(status_file.read_text())
        except Exception:
            continue
        runs.append(dict(name=status_file.parent.name,
                         scenario_updates=data.get('scenario_updates', {}),
                         rendered_at=data.get('rendered_at', {}),
                         errors=data.get('errors', {}),
                         render_id=data.get('render_id', 0),
                         durations_ms=data.get('durations_ms', {}),
                         updated_at=data.get('updated_at', ''),
                         updated_epoch=data.get('updated_epoch', 0)))
    runs.sort(key=lambda r: r['updated_epoch'], reverse=True)
    return runs


def _save_gif(frames, path, fps=12, loop=True, archive=None):
    """Write frames as a GIF and return its playback length in milliseconds.

    Args:
        frames: List of PIL RGB images.
        path: Destination file; replaced atomically.
        fps: Playback frame rate.
        loop: If False the GIF plays once (no NETSCAPE loop block).
        archive: Optional second path that receives a looping copy.

    Returns:
        Total frame duration in milliseconds.
    """
    from PIL import Image
    durations = [(round((i + 1) * 100 / fps) - round(i * 100 / fps)) * 10 for i in range(len(frames))]
    # 256-colour palette per frame without dithering keeps the colours exact.
    quantized = [img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
                 for img in frames]
    targets = [(Path(path), loop)] + ([(Path(archive), True)] if archive is not None else [])
    for target, looping in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + '.tmp')
        options = dict(loop=0) if looping else {}
        quantized[0].save(temporary, format='GIF', save_all=True, append_images=quantized[1:],
                          duration=durations, disposal=2, optimize=False, **options)
        # Atomic swap: the dashboard never serves a half-written GIF.
        os.replace(temporary, target)
    return sum(durations)


def _rollout_frames(mac, config, factory, coach=None):
    """One greedy episode, run exactly like support/evaluation.py, rendered with PIL."""
    # Returns the 146 frames (reset state + 145 steps) as PIL images. The coach,
    # if given, recomputes the team strategy every ``centralized_every`` steps
    # (its mean, as in the author's test code); actions are greedy (epsilon 0).
    import torch
    from environment.env_wrappers import DummyVecEnv
    from main import reset_wrapper, step_wrapper

    env = DummyVecEnv([factory])
    try:
        device = getattr(config, 'device', 'cpu')
        o, e, c, m, ms = reset_wrapper(env)
        frames = [render_mpe_pil_frame(env.envs[0])]
        previous_action = torch.zeros(o.shape[:2], dtype=torch.long, device=device)
        hidden = mac.init_hidden(o.shape[0], o.shape[1])
        full = 'full' in str(getattr(config, 'method', ''))
        centralized_every = int(getattr(config, 'centralized_every', 1) or 1)
        for t in range(int(getattr(config, 'max_steps', 145))):
            if full:
            # "full" methods observe everything: use the full mask.
                m = ms
            inputs = mac.tensorize(o, e, c, m, ms)
            if coach is not None and t % centralized_every == 0:
                _, strategy, _ = coach(inputs[0], inputs[1], inputs[2], inputs[4])
                active = inputs[4].sum(-1).gt(0).float()
                mac.set_team_strategy(strategy * active.unsqueeze(-1))
            actions, hidden = mac.step(*inputs, hidden, previous_action, epsilon=0.0)
            previous_action = torch.as_tensor(actions, dtype=torch.long, device=device)
            o, e, m, ms, _, _ = step_wrapper(env, actions)
            frames.append(render_mpe_pil_frame(env.envs[0]))
        return frames
    finally:
        try:
            env.close()
        except Exception:
            pass


def run_dashboard(experiment_dir, port=8080):
    """Serve the dashboard for one experiment until Ctrl+C.

    Args:
        experiment_dir: Experiment directory (e.g. ``results/run5``).
        port: TCP port to listen on (all interfaces).

    Raises:
        FileNotFoundError: If the experiment directory does not exist.
    """
    exp_path = Path(experiment_dir).resolve()
    if not exp_path.exists():
        raise FileNotFoundError(f"Experiment directory does not exist: {exp_path}")

    (exp_path / 'dashboard').mkdir(parents=True, exist_ok=True)
    DashboardHandler.experiment_dir = str(exp_path)

    server_address = ('', int(port))
    httpd = HTTPServer(server_address, DashboardHandler)
    print("=" * 70)
    print(f"🚀 MARL Live Dashboard running for: {exp_path.name}")
    print(f"👉 Open in browser: http://localhost:{port}")
    print("=" * 70, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
        httpd.server_close()


def main(args=None):
    """Command-line entry point: ``python -m support.dashboard --experiment DIR [--port N]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, default=Path('results/comparison'))
    parser.add_argument('--port', type=int, default=8080)
    parsed = parser.parse_args(args)
    run_dashboard(parsed.experiment, parsed.port)


if __name__ == '__main__':
    main()
