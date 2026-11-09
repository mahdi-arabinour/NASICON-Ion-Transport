"""Offline, immutable provenance/DOI checks; no numerical fitting."""
import csv
import pathlib
import unittest
from collections import defaultdict
R=pathlib.Path(__file__).resolve().parents[1]
def read(p):
    with (R/p).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
class TestSourceAttribution(unittest.TestCase):
    def test_original_ledger_to_source_crosswalk(self):
        raw=read('data/literature/source_references.csv')
        cross=read('data/literature/source_attribution_crosswalk.csv')
        self.assertEqual(len(raw),len(cross))
        pairs={x['record_id']:x for x in cross}
        self.assertEqual(len(pairs),122)
        for x in raw:
            y=pairs[x['record_id']]
            self.assertEqual(x['doi'],y['archived_ledger_doi'])
            self.assertEqual(x['conductivity_S_cm'],y['conductivity_S_cm'])
            self.assertEqual(x['temperature_C'],y['temperature_C'])
            self.assertEqual('A1_FULL_PRIMARY_VERIFIED',y['evidence_class'])
    def test_curated_and_feature_doi_grouping_is_reconciled(self):
        cross=read('data/literature/source_attribution_crosswalk.csv')
        groups=defaultdict(set)
        for x in cross:groups[x['composition_key']].add(x['model_source_doi'])
        curated=read('data/curated/analysis_dataset.csv')
        feature={x['composition_key']:x for x in read('ml/results/grouped_validation/analysis_features.csv')}
        audit={x['composition_key']:x for x in read('validation/publication_group_reconciliation.csv')}
        self.assertEqual(len(curated),len(feature));self.assertEqual(len(curated),len(audit));self.assertEqual(len(curated),107)
        for t in curated:
            key=t['composition_key']
            self.assertEqual(groups[key],set(t['primary_source_dois'].split(';')))
            self.assertEqual(feature[key]['primary_source_dois'],t['primary_source_dois'])
            self.assertEqual(audit[key]['frozen_model_dois'],';'.join(sorted(groups[key])))
    def test_ten_author_reconciliations_and_explicit_locator_gaps(self):
        c=read('data/literature/source_attribution_crosswalk.csv')
        self.assertEqual(sum(x['archived_ledger_doi']!=x['model_source_doi'] for x in c),10)
        self.assertEqual(sum(x['locator_scope']=='DIRECT_PUBLISHER_ABSTRACT_NUMERIC' for x in c),2)
        self.assertEqual(sum(x['locator_scope']=='PRIMARY_FIGURE_GRAPH_CONSISTENT_EXACT_POINT_UNVERIFIED' for x in c),3)
        self.assertEqual(sum(x['locator_scope'] in ('POINTWISE_LOCATOR_NOT_IN_RELEASE','CONTEXTUAL_FIGURE_NUMERIC_PINPOINT_PENDING') for x in c),0)
        for rid in ['NASICON_RAW_0289','NASICON_RAW_0290','NASICON_RAW_0291','NASICON_RAW_0293']:
            v=next(x for x in c if x['record_id']==rid)
            self.assertEqual(v['model_source_doi'],'10.1002/aenm.201902373')
        self.assertEqual(len(read('validation/source_locator_followup.csv')),6)
        historical=read('validation/source_locator_followup.csv')
        he=next(x for x in historical if x['record_id']=='NASICON_RAW_0252')
        self.assertTrue(he['measurement_status'].startswith('DIRECT_SOURCE_NUMERIC_LOCATOR_CONFIRMED'))
    def test_raw0252_direct_source_override_does_not_change_frozen_inputs(self):
        amendments=read('data/literature/verified_direct_source_amendments.csv')
        self.assertEqual(len(amendments),1)
        a=amendments[0]
        self.assertEqual(a['record_id'],'NASICON_RAW_0252')
        self.assertEqual(a['verified_direct_source_doi'],'10.1002/aenm.202403877')
        led=next(x for x in read('data/literature/source_references.csv') if x['record_id']=='NASICON_RAW_0252')
        cross=next(x for x in read('data/literature/source_attribution_crosswalk.csv') if x['record_id']=='NASICON_RAW_0252')
        derived=next(x for x in read('data/curated/total_conductivity/source_component_classification.csv') if x['record_id']=='NASICON_RAW_0252')
        self.assertEqual(led['conductivity_S_cm'],'9.2e-05')
        self.assertEqual(led['temperature_C'],'23.0')
        self.assertEqual(led['conductivity_component'],'ionic conductivity')
        self.assertEqual(led['doi'],'10.1016/0167-2738(81)90255-1')
        self.assertEqual(led['verified_direct_source_doi'],a['verified_direct_source_doi'])
        self.assertEqual(cross['verified_direct_source_doi'],a['verified_direct_source_doi'])
        self.assertEqual(cross['model_source_doi'],led['doi'])
        self.assertEqual(derived['included_in_total'],'False')
        self.assertEqual(a['source_conductivity_component'],'total Na-ion conductivity')
        self.assertTrue(a['source_temperature'].startswith('room temperature'))
    def test_five_locators_and_frozen_cohort_flags(self):
        evidence=read('data/literature/verified_numeric_locator_evidence.csv')
        followup=read('validation/source_locator_followup.csv')
        src={r['record_id']:r for r in read('data/literature/source_references.csv')}
        cross={r['record_id']:r for r in read('data/literature/source_attribution_crosswalk.csv')}
        derived={r['record_id']:r for r in read('data/curated/total_conductivity/source_component_classification.csv')}
        ids={'NASICON_RAW_0275','NASICON_RAW_0276','NASICON_RAW_0300','NASICON_RAW_0301','NASICON_RAW_0302'}
        self.assertEqual({r['record_id'] for r in evidence},ids)
        self.assertEqual(len(followup),6)
        self.assertEqual(sum(r['evidence_type']=='DIRECT_PUBLISHER_ABSTRACT' for r in evidence),2)
        self.assertEqual(sum(r['evidence_type']=='PRIMARY_FIGURE_GRAPH_CONSISTENCY_ONLY' for r in evidence),3)
        expected={'NASICON_RAW_0275':('0.00096','25.0','10.1021/acs.jpcc.1c06968'),
                  'NASICON_RAW_0276':('0.0024','25.0','10.1021/acs.jpcc.1c06968'),
                  'NASICON_RAW_0300':('0.0015','25.0','10.1002/aenm.201901205'),
                  'NASICON_RAW_0301':('0.00067','25.0','10.1002/aenm.201901205'),
                  'NASICON_RAW_0302':('0.0011','25.0','10.1002/aenm.201901205')}
        for r in evidence:
            rid=r['record_id'];val,temp,doi=expected[rid]
            self.assertEqual((r['archived_conductivity_S_cm'],r['frozen_temperature_C'],r['source_doi']),(val,temp,doi))
            self.assertEqual((src[rid]['conductivity_S_cm'],src[rid]['temperature_C'],src[rid]['doi']),(val,temp,doi))
            self.assertEqual(cross[rid]['model_source_doi'],doi)
            self.assertEqual(derived[rid]['included_in_total'],'False')
            self.assertEqual(derived[rid]['conductivity_component'],src[rid]['conductivity_component'])
            self.assertEqual(r['exact_pointwise_graph_replay_completed'],'False')
            self.assertEqual(src[rid]['source_location'],cross[rid]['source_location_in_ledger'])
            if r['evidence_type']=='PRIMARY_FIGURE_GRAPH_CONSISTENCY_ONLY':
                self.assertEqual(r['numeric_value_exactly_reported'],'False')
                self.assertIn('total conductivity',r['source_component'])
            else:
                self.assertEqual(r['numeric_value_exactly_reported'],'True')
        historical={r['record_id']:r for r in followup}
        self.assertIn('DIRECT_SOURCE_NUMERIC_LOCATOR_CONFIRMED',historical['NASICON_RAW_0252']['measurement_status'])
        self.assertIn('DIRECT_PUBLISHER_ABSTRACT',historical['NASICON_RAW_0275']['measurement_status'])
        self.assertIn('DIRECT_PUBLISHER_ABSTRACT',historical['NASICON_RAW_0276']['measurement_status'])
        for rid in ('NASICON_RAW_0300','NASICON_RAW_0301','NASICON_RAW_0302'):
            self.assertIn('EXACT_DIGITIZATION_UNVERIFIED',historical[rid]['measurement_status'])
if __name__=='__main__':unittest.main()
