"""Path integrity of final NASICON main-figure sources; no simulations or refits."""
import csv
import hashlib
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'validation/FIGURE_EDITION_MANIFEST.csv'
METRICS = ROOT / 'validation/scientific_checks/force/results/snapshot_force_metrics.tsv'
PREFIX = 'validation/scientific_checks/force/results/raw_forces/'
S1 = 'transport/analysis/three_seed_controls/source_data/F2_F3_three_seed_8ps_transcription.csv'
S2 = 'transport/analysis/three_seed_controls/source_data/F2_F3_three_seed_matched_lag_cutoff_transcription.csv'


def table(path, delimiter=','):
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


class TestMainFigureSources(unittest.TestCase):
    def test_exact_main_figure_manifest_and_source_paths(self):
        data = table(MANIFEST)
        self.assertEqual(len(data), 54)
        main = {row['figure_number']: row for row in data if row['edition'] == 'main'}
        self.assertEqual(set(main), {str(i) for i in range(1, 11)})
        for row in data:
            figure = ROOT / row['figure_file']
            self.assertTrue(figure.is_file(), row['figure_file'])
            self.assertEqual(hashlib.sha256(figure.read_bytes()).hexdigest(), row['image_sha256'])
            for rel in row['upstream_repository_paths'].split(' | '):
                self.assertTrue((ROOT / rel).exists(), (row['figure_file'], rel))
        for row in main.values():
            self.assertEqual(row['verification_scope'], 'SOURCE_PRESENT_PLOT_REPLAY_PENDING')
        self.assertIn(S1, main['7']['upstream_repository_paths'])
        self.assertIn(S1, main['8']['upstream_repository_paths'])
        self.assertIn(S2, main['8']['upstream_repository_paths'])
        self.assertIn('validation/scientific_checks/force/results/raw_forces', main['10']['upstream_repository_paths'])

    def test_three_seed_transcription_scope_is_not_two_seed_legacy(self):
        summary = table(ROOT / S1)
        self.assertEqual(len(summary), 6)
        for comp in ('F2', 'F3'):
            self.assertEqual({r['velocity_seed'] for r in summary if r['composition'] == comp},
                             {'20260810', '20260811', '20260812'})
        matching = table(ROOT / S2)
        self.assertEqual(len(matching), 9)
        self.assertEqual({r['lag_ps'] for r in matching}, {'4', '8', '12'})
        self.assertEqual({r['cutoff_A'] for r in matching}, {'3.85', '3.95', '4.05'})

    def test_force_index_resolves_to_all_twelve_per_atom_tables(self):
        rows = table(METRICS, '\t')
        self.assertEqual(len(rows), 12)
        refs = []
        for row in rows:
            rel = row['raw_force_table']
            self.assertEqual(rel, PREFIX + row['run_id'] + '_forces.tsv')
            path = ROOT / rel
            self.assertTrue(path.is_file(), rel)
            with path.open('r', encoding='utf-8', newline='') as stream:
                self.assertEqual(sum(1 for _ in stream)-1, int(row['natoms']))
            refs.append(rel)
        self.assertEqual(len(set(refs)), 12)
        self.assertEqual({p.name for p in (ROOT/PREFIX).glob('*_forces.tsv')},
                         {pathlib.Path(rel).name for rel in refs})

if __name__ == '__main__':
    unittest.main()
