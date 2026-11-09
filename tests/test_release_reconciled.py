"""Source-content-only checks: no ML fitting or physical simulation."""
import csv, hashlib, pathlib, unittest
R=pathlib.Path(__file__).resolve().parents[1]

class ReleaseLinkage(unittest.TestCase):
    def test_si_references_exist(self):
        with (R/'validation/SI_REPOSITORY_REFERENCE_AUDIT.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows),15)
        for x in rows:
            self.assertEqual(x['resolves'],'YES')
            self.assertTrue((R/x['release_reference']).exists(),x['release_reference'])

    def test_accepted_qe_structures_are_linked(self):
        with (R/'dft/qe_evidence/finalist_dft_status.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),5)
        accepted=[x for x in rows if x['dft_status']=='CONVERGED']
        self.assertEqual(len(accepted),4)
        self.assertEqual([x['dft_status'] for x in rows if x['dft_finalist']=='F4'],['NOT_CONVERGED'])
        for row in accepted:
            self.assertTrue((R/row['accepted_dft_structure']).is_file(),row['accepted_dft_structure'])

    def test_md_archive_replay_results_have_exact_frozen_hashes(self):
        m=R/'transport/analysis/raw_frame_replay/REPLAY_OUTPUT_SHA256SUMS.txt'
        checked=0
        for line in m.read_text().splitlines():
            if '  ' not in line:continue
            s,rel=line.split('  ',1)
            if not rel.startswith('outputs/'):continue
            p=R/'transport/analysis/raw_frame_replay'/rel
            self.assertTrue(p.is_file(),rel)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),s,rel)
            checked+=1
        self.assertEqual(checked,139)

    def test_canonical_literature_and_derived_cohorts(self):
        # One literature observation ledger; restricted target tables are derived views.
        def rows(rel):
            with (R/rel).open(newline='',encoding='utf-8-sig') as f:
                return list(csv.DictReader(f))
        ledger=rows('data/literature/source_references.csv')
        classes=rows('data/curated/total_conductivity/source_component_classification.csv')
        total=rows('data/curated/total_conductivity/total_66_measurements.csv')
        targets=rows('data/curated/total_conductivity/total_58_targets.csv')
        ambient=rows('data/curated/total_conductivity/total_25C_49_targets.csv')
        all_ambient=rows('data/curated/total_conductivity/exact_25C_92_targets_ledger_DOI.csv')
        ids={x['record_id'] for x in ledger}
        self.assertEqual((len(ids),len(classes),len(total),len(targets),len(ambient),len(all_ambient)),(122,122,66,58,49,92))
        self.assertEqual({x['record_id'] for x in classes},ids)
        self.assertTrue({x['record_id'] for x in total} <= ids)
        self.assertEqual(len({x['composition_key'] for x in targets}),58)
        self.assertEqual(len({x['composition_key'] for x in ambient}),49)
        self.assertTrue({x['composition_key'] for x in ambient}<={x['composition_key'] for x in targets})

    def test_original_md_reference_maps_to_existing_run_outputs(self):
        import hashlib
        with (R/'transport/analysis/trajectory_sensitivity/reference_tamsd_paths.csv').open(newline='') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),15)
        for row in rows:
            source=R/row['repository_relative_path']
            self.assertTrue(source.is_file(),str(source))
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),row['sha256'])

if __name__=='__main__': unittest.main()
