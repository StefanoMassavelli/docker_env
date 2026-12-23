"""Tests of the final-evaluation dashboard (dycon.eval_dashboard).

* finds every eval.json of a fake results tree, newest first, with labels, mode, step and time;
* empty results -> the exact command to run;
* figures and per-scenario values (box plots) served only from evaluation folders (no path escape);
* the server answers on a free port when the preferred one is busy, without TensorBoard;
* the page has the run / set / checkpoint selectors, the table, the chart (bars / box plots) and the card box plots.
"""
import json
import socket
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dycon_test_utils import HAS_TORCH   # noqa: E402


def fake_eval(results, tag, method, seed, set_='S5', ckpt='best', when='2026-11-18T10:00:00Z', reward=10.0, mode='A'):
    """Write one eval.json (+ a dummy figure) like dycon.final_eval does."""
    from dycon.eval_metrics import METRICS
    folder = Path(results) / tag / method / ('seed%d' % seed) / 'evals' / ('%s_%s_%s' % (set_, ckpt, when[:10]))
    folder.mkdir(parents=True)
    stats = {m: dict(n=10, mean=reward if m == 'reward' else 1.0, std=2.0, var=4.0, median=1.0, min=0.0, max=3.0,
                     ci95=[0.5, 1.5]) for m in METRICS}
    data = dict(run='%s/%s/seed%d' % (tag, method, seed), method=method, seed=seed, set=set_, checkpoint=ckpt,
                checkpoint_step=4700320, obs_mode=mode, episodes=10, evaluated_local=when.replace('Z', '+09:00'),
                evaluated_utc=when, metrics=stats, defense_success_rate_pooled=dict(caught=3, failed=1, rate=0.75),
                episode_rewards=[reward + i for i in range(10)],
                per_episode={m: [None if m == 'defense_success_rate' and i == 0 else float(i) for i in range(10)]
                             for m in METRICS if m != 'reward'})
    (folder / 'eval.json').write_text(json.dumps(data))
    (folder / 'final_eval_hist.png').write_bytes(b'\x89PNG fake')
    return folder


class TestData(unittest.TestCase):
    """find_evals / api_evals / figure_path."""

    def test_find(self):
        """Every evaluation found, newest first, with label / mode / step / time."""
        from dycon.eval_dashboard import api_evals, find_evals
        with tempfile.TemporaryDirectory() as tmp:
            fake_eval(tmp, 'T_a', 'dycon', 1001, when='2026-11-18T10:00:00Z')
            fake_eval(tmp, 'T_a', 'dycon', 1003, when='2026-11-18T11:00:00Z')
            fake_eval(tmp, 'T_b', 'copa', 1001, set_='D3to5', when='2026-11-18T09:00:00Z', mode='A')
            ev = find_evals(tmp, labels={'copa': 'B3 COPA'})
            self.assertEqual([e['run'] for e in ev], ['T_a/dycon/seed1003', 'T_a/dycon/seed1001', 'T_b/copa/seed1001'])
            self.assertEqual(ev[2]['label'], 'B3 COPA')
            self.assertEqual((ev[0]['obs_mode'], ev[0]['checkpoint_step'], ev[0]['set']), ('A', 4700320, 'S5'))
            self.assertEqual(ev[0]['figures'], ['final_eval_hist.png'])
            api = api_evals(tmp)
            self.assertEqual(api['sets'], ['D3to5', 'S5'])
            self.assertIsNone(api['empty_help'])

    def test_run_filter(self):
        """--run: only those tags (or one seed id); unknown runs are refused with exit code 2."""
        from dycon.eval_dashboard import api_evals, find_evals, main, unknown_runs
        with tempfile.TemporaryDirectory() as tmp:
            fake_eval(tmp, 'T_a', 'dycon', 1001, when='2026-11-18T10:00:00Z')
            fake_eval(tmp, 'T_a', 'dycon', 1003, when='2026-11-18T11:00:00Z')
            fake_eval(tmp, 'T_ab', 'dycon', 1001, when='2026-11-18T12:00:00Z')   # prefix of no other tag
            fake_eval(tmp, 'T_b', 'copa', 1001, when='2026-11-18T09:00:00Z')
            self.assertEqual({e['tag'] for e in find_evals(tmp, labels={}, runs=['T_a'])}, {'T_a'})
            self.assertEqual(len(find_evals(tmp, labels={}, runs=['T_a'])), 2)
            self.assertEqual([e['run'] for e in find_evals(tmp, labels={}, runs=['T_a/dycon/seed1003'])],
                             ['T_a/dycon/seed1003'])
            self.assertEqual({e['tag'] for e in find_evals(tmp, labels={}, runs=['T_a', 'T_b'])}, {'T_a', 'T_b'})
            self.assertEqual(len(find_evals(tmp, labels={})), 4)
            api = api_evals(tmp, ['T_b'])
            self.assertEqual((api['runs'], [e['tag'] for e in api['evals']]), (['T_b'], ['T_b']))
            self.assertEqual(unknown_runs(tmp, ['T_a', 'T_zz']), ['T_zz'])
            self.assertEqual(main(['--logdir', tmp, '--run', 'T_zz']), 2)

    def test_empty(self):
        """No evaluation -> message with the exact command."""
        from dycon.eval_dashboard import api_evals
        with tempfile.TemporaryDirectory() as tmp:
            api = api_evals(tmp)
            self.assertEqual(api['evals'], [])
            self.assertIn('python3 -B -m dycon.evaluate --run <TAG>', api['empty_help'])

    def test_episode_values(self):
        """Per-scenario values of every metric (reward from episode_rewards); unknown / escaping ids -> None."""
        from dycon.eval_dashboard import episode_values
        from dycon.eval_metrics import METRICS
        with tempfile.TemporaryDirectory() as tmp:
            rel = fake_eval(tmp, 'T_a', 'dycon', 1001, reward=10.0).relative_to(tmp).as_posix()
            values = episode_values(tmp, rel)
            self.assertEqual(set(values), set(METRICS))
            self.assertEqual(values['reward'][:2], [10.0, 11.0])
            self.assertIsNone(values['defense_success_rate'][0])
            self.assertEqual(len(values['deliveries']), 10)
            for bad in ('', rel + '/../../../..', '../' + rel, 'T_a/dycon/seed1001/evals/nope_x_y'):
                self.assertIsNone(episode_values(tmp, bad), bad)

    def test_figure_path(self):
        """Only the known figure names inside an evals/ folder are served."""
        from dycon.eval_dashboard import figure_path
        with tempfile.TemporaryDirectory() as tmp:
            folder = fake_eval(tmp, 'T_a', 'dycon', 1001)
            rel = folder.relative_to(tmp).as_posix()
            self.assertEqual(figure_path(tmp, rel, 'final_eval_hist.png'), (folder / 'final_eval_hist.png').resolve())
            self.assertIsNone(figure_path(tmp, rel, 'eval.json'))
            self.assertIsNone(figure_path(tmp, rel + '/../../../..', 'final_eval_hist.png'))
            self.assertIsNone(figure_path(tmp, '../' + rel, 'final_eval_hist.png'))


@unittest.skipUnless(HAS_TORCH, 'container only (same environment as the other dashboard tests)')
class TestTrainingCurves(unittest.TestCase):
    """Val reward during training of the selected evaluations' runs (user, 2026-11-30)."""

    @staticmethod
    def history(run_dir, best=True):
        (run_dir / 'val_history.csv').write_text('env_steps,val_M1_mean,val_M1_std,val_M5_disagreement,n_scenarios\n'
                                                 '100000,-5.0,1.0,,200\n200000,12.5,1.0,,200\n300000,8.0,1.0,,200\n')
        if best:
            (run_dir / 'best_val.json').write_text(json.dumps(dict(score=12.5, step=200000)))

    def test_curve_and_best(self):
        from dycon.eval_dashboard import training_curve
        with tempfile.TemporaryDirectory() as tmp:
            folder = fake_eval(tmp, 'T_a', 'dycon', 1001)
            eval_id = folder.relative_to(tmp).as_posix()
            self.assertIsNone(training_curve(tmp, eval_id))                     # no history yet
            self.history(folder.parent.parent)
            c = training_curve(tmp, eval_id)
            self.assertEqual(c['steps'], [100000, 200000, 300000])
            self.assertEqual(c['val'], [-5.0, 12.5, 8.0])
            self.assertEqual((c['best_step'], c['best_score']), (200000, 12.5))
            (folder.parent.parent / 'best_val.json').unlink()                   # without best_val.json: highest point
            self.assertEqual(training_curve(tmp, eval_id)['best_step'], 200000)
            self.assertIsNone(training_curve(tmp, '../../etc/passwd'))          # outside the logdir: refused

    def test_save_folder_rules(self):
        """Save: results/<today>_<name>/media, only letters / digits / . _ -; an existing dated folder is refused (409)."""
        from datetime import date
        from dycon.eval_dashboard import save_folder
        today = date.today().isoformat()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target, err = save_folder('v4_vs_baselines-1.0', root)
            self.assertEqual((target, err), (root / (today + '_v4_vs_baselines-1.0') / 'media', None))
            for bad in ('', '..', 'a/b', '../x', 'with space', 'x' * 81):
                self.assertIsNone(save_folder(bad, root)[0], bad)
            (root / (today + '_taken')).mkdir()
            self.assertEqual(save_folder('taken', root), (None, 'exists'))

    def test_page_order(self):
        """The curves card sits after the box-plot chart and before the per-evaluation cards."""
        from dycon.eval_dashboard import PAGE
        self.assertIn('/api/curves?ids=', PAGE)
        self.assertIn('window.prompt(', PAGE)                                    # Save asks for the folder name
        self.assertIn('&name=', PAGE)
        self.assertIn('function runCurves(', PAGE)                               # mean +- std per run
        self.assertIn("e.id.split('/evals/')[0]", PAGE)                          # one evaluation per seed folder
        self.assertLess(PAGE.index('id="chart"'), PAGE.index('id="curves"'))
        self.assertLess(PAGE.index('id="curves"'), PAGE.index('id="cards"'))


class TestServer(unittest.TestCase):
    """The HTTP server on a busy port."""

    def test_serve_free_port(self):
        """Preferred port busy -> next free one; page and API answer; no TensorBoard involved."""
        from http.server import ThreadingHTTPServer
        from dycon import eval_dashboard
        from dycon.launch_dashboards import free_port
        busy = socket.socket()
        busy.bind(('', 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            fake_eval(tmp, 'T_a', 'dycon', 1001)
            chosen = free_port(port)
            self.assertNotEqual(chosen, port)
            eval_dashboard.Handler.logdir = Path(tmp)
            httpd = ThreadingHTTPServer(('', chosen), eval_dashboard.Handler)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                page = urllib.request.urlopen('http://localhost:%d/' % chosen, timeout=5).read().decode()
                for marker in ('id="set"', 'id="ckpt"', 'id="groups"', 'id="table"', 'id="chart"', 'id="cards"',
                               'value="boxrun"', 'value="boxseed"', 'data-box=', 'function boxStats'):
                    self.assertIn(marker, page)
                eid = json.loads(urllib.request.urlopen('http://localhost:%d/api/evals' % chosen, timeout=5).read())['evals'][0]['id']
                values = json.loads(urllib.request.urlopen('http://localhost:%d/api/episodes?eval=%s' % (chosen, eid),
                                                           timeout=5).read())
                self.assertEqual(len(values['reward']), 10)
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen('http://localhost:%d/api/episodes?eval=../x' % chosen, timeout=5)
                api = json.loads(urllib.request.urlopen('http://localhost:%d/api/evals' % chosen, timeout=5).read())
                self.assertEqual(len(api['evals']), 1)
            finally:
                httpd.shutdown()
                httpd.server_close()
                busy.close()


if __name__ == '__main__':
    unittest.main()
