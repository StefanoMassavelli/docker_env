"""Independent checks for pooled episodes vs training-seed means."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from support.common import digest
from support.summarization import load_episodes, main, summarize_tasks


def episode(seed, index, value, method='copa', environment='five_agents'):
    """Build one episode-log row with the given identifiers and metric values."""
    return dict(condition=method, environment=environment, training_seed=seed, episode=index,
                undiscounted_team_return=value, resource_pickups=value,
                resource_deliveries=value, defense_successes=value, defense_failures=0)


def write_rows(path, rows):
    """Write episode rows to a task_metrics.csv-style file."""
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def read_rows(path):
    """Read a CSV output file into a list of row dicts."""
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


class EpisodeStatisticsTests(unittest.TestCase):
    """Statistics written by support/summarization.py."""
    def test_three_seeds_fifty_episodes_matches_known_population_statistics(self):
        """Pooled and seed-mean statistics match values computed independently with numpy."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / 'task_metrics.csv'
            rows = [episode(seed, i, base + i) for seed, base in [(1000, 0), (1001, 50), (1002, 100)] for i in range(50)]
            write_rows(path, rows); original = digest(path)
            summarize_tasks(root / 'statistics', path)
            pooled = next(r for r in read_rows(root / 'statistics/method_episode_summary.csv') if r['metric'] == 'resource_pickups')
            self.assertEqual((int(pooled['n_seeds']), int(pooled['total_episodes'])), (3, 150))
            self.assertEqual((int(pooled['min_episodes_per_seed']), int(pooled['max_episodes_per_seed'])), (50, 50))
            self.assertEqual(float(pooled['mean']), 74.5)
            self.assertAlmostEqual(float(pooled['std_across_episodes_ddof0']), np.sqrt((150**2 - 1) / 12))
            self.assertAlmostEqual(float(pooled['std_across_seed_means_ddof0']), np.sqrt(5000 / 3))
            self.assertEqual(digest(path), original)

    def test_unequal_counts_keep_episode_weight_and_seed_weight_distinct(self):
        """With unequal episode counts, episode-weighted and seed-weighted means differ as defined."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / 'task_metrics.csv'
            write_rows(path, [episode(0, i, 0) for i in range(3)] + [episode(1, 0, 10)])
            summarize_tasks(root / 'out', path)
            row = next(r for r in read_rows(root / 'out/method_episode_summary.csv') if r['metric'] == 'resource_pickups')
            self.assertEqual(float(row['mean']), 2.5)
            self.assertAlmostEqual(float(row['std_across_episodes_ddof0']), np.sqrt(18.75))
            self.assertEqual(float(row['mean_of_seed_means']), 5)
            self.assertEqual(float(row['std_across_seed_means_ddof0']), 5)
            self.assertEqual((row['min_episodes_per_seed'], row['max_episodes_per_seed']), ('1', '3'))

    def test_methods_environments_and_filters_are_separated_and_legacy_alias_supported(self):
        """Groups stay separate, filters work, and the legacy ``without_vi`` name is accepted."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / 'task_metrics.csv'
            write_rows(path, [episode(0, 0, 2), episode(1, 0, 4), episode(0, 0, 50, method='aqmix'),
                              episode(0, 0, 100, environment='six_agents'), episode(0, 0, 9, method='without_vi')])
            summarize_tasks(root / 'all', path)
            rows = read_rows(root / 'all/method_episode_summary.csv')
            self.assertEqual(len(rows), 4 * 5)
            self.assertIn('copa_without_vi', {r['condition'] for r in rows})
            summarize_tasks(root / 'one', path, methods=['copa'], seeds=[0], environments=['five_agents'])
            rows = read_rows(root / 'one/method_episode_summary.csv')
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(float(r['mean']) == (0 if r['metric'] == 'defense_failures' else 2)
                                and float(r['std_across_episodes_ddof0']) == 0 for r in rows))
            for filters in [dict(seeds=[1000]), dict(methods=['copa', 'unknown']), dict(environments=['missing'])]:
                with self.subTest(filters=filters), self.assertRaises(ValueError):
                    load_episodes(path, **filters)

    def test_invalid_or_duplicate_episode_data_is_rejected_before_output(self):
        """Invalid or duplicate rows fail before any output file is written."""
        bad = []
        for metric, value in [('resource_pickups', -1), ('resource_deliveries', .5),
                              ('defense_successes', float('nan')), ('undiscounted_team_return', float('inf')),
                              ('training_seed', '1.5'), ('episode', -1), ('resource_pickups', '')]:
            row = episode(0, 0, 1); row[metric] = value; bad.append([row])
        bad.append([episode(0, 0, 1), episode(0, 0, 1)])
        row = episode(0, 0, 1); row['reward_reconstruction_verified'] = False; bad.append([row])
        for rows in bad:
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); path = root / 'task_metrics.csv'; write_rows(path, rows)
                with self.assertRaises(ValueError):
                    summarize_tasks(root / 'out', path)
                self.assertFalse((root / 'out').exists())

    def test_missing_columns_and_empty_input_are_rejected(self):
        """Missing columns and an empty log are rejected."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'task_metrics.csv'
            path.write_text('condition,episode\ncopa,0\n')
            with self.assertRaisesRegex(ValueError, 'Missing episode log columns'):
                load_episodes(path)
            write_rows(path, [episode(0, 0, 1)])
            path.write_text(path.read_text().splitlines()[0] + '\n')
            with self.assertRaisesRegex(ValueError, 'No matching episodes'):
                load_episodes(path)

    def test_cli_reads_only_csv_and_records_input_provenance(self):
        """The command line works from the CSV alone and records the input path and hash."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / 'task_metrics.csv'
            write_rows(path, [episode(1000, 0, 7)])
            self.assertEqual(main(['--input', str(path)]), 0)
            metadata = json.loads((root / 'statistics/aggregation.json').read_text())
            self.assertEqual(metadata['selected_seeds'], [1000])
            self.assertEqual(metadata['input_sha256'], digest(path))
            self.assertEqual(metadata['ddof'], 0)


if __name__ == '__main__':
    unittest.main()
