#!/usr/bin/env python3
"""Offline audit of the exact author-approved NASICON tree and stored science."""
import csv
import hashlib
import json
import pathlib
import re
import sys
from collections import Counter

ROOT_FILES={'README.md','CITATION.cff','LICENSES.md','requirements.txt','reproduce.sh'}
ROOT_DIRS={'raw_md','data','ml','screening','structures','chgnet','transport','dft','figures','validation','tests'}
CHILDREN={'data':{'literature','curated'},'ml':{'scripts','results'},
          'screening':{'composition_space','predictions','selected_10'},
          'structures':{'explicit_100','finalists_5'},
          'chgnet':{'static','md_800K','md_multitemp'},
          'transport':{'results','analysis','raw_trajectory_manifest'},
          'dft':{'frozen_inputs','portable_runs','qe_evidence'}}
RUNTIME_CACHE_NAMES = {'__pycache__','.pytest_cache','.mypy_cache','.ruff_cache'}

def runtime_generated(p, root):
 return p.suffix in {'.pyc','.pyo'} or bool(set(p.relative_to(root).parts) & RUNTIME_CACHE_NAMES)

CORE={
 'data/literature/source_references.csv':122,
 'data/curated/analysis_dataset.csv':107,
 'screening/composition_space/candidate_universe.csv':38325,
 'screening/predictions/candidate_predictions.csv':38325,
 'screening/selected_10/top100_ensemble_comparison.csv':100,
 'screening/selected_10/selected_candidates.csv':10,
 'structures/explicit_100/structure_registry.csv':100,
 'structures/finalists_5/FINALISTS.csv':5,
 'transport/analysis/na_participation/evidence/per_run_45.csv':45,
 'dft/qe_evidence/finalist_dft_status.csv':5,
}

def shasum(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def load_csv(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def verify(root):
 root=pathlib.Path(root).resolve()
 errors=[]; warnings=[]; counts={}
 root_items={x.name for x in root.iterdir() if x.name not in RUNTIME_CACHE_NAMES}
 if root_items != ROOT_FILES|ROOT_DIRS:
  errors.append('Root names mismatch: missing '+str(sorted(ROOT_FILES|ROOT_DIRS-root_items))+'; extra '+str(sorted(root_items-(ROOT_FILES|ROOT_DIRS))))
 for k, names in CHILDREN.items():
  got={x.name for x in (root/k).iterdir() if x.is_dir() and x.name not in RUNTIME_CACHE_NAMES}
  if got!=names:errors.append(f'{k}/ subfolders expected {sorted(names)}, got {sorted(got)}')
 for p in root.rglob('*'):
  if runtime_generated(p,root):continue
  parts={c.lower() for c in p.relative_to(root).parts}
  if parts & {'publication','publication.old','publication_old','publication-current','publication-current-old','__pycache__','.pytest_cache'}:
   errors.append('Forbidden release folder: '+str(p.relative_to(root)))
 table={}
 for key,n in CORE.items():
  p=root/key
  if not p.is_file():errors.append('Missing required: '+key);continue
  try:rows=load_csv(p)
  except Exception as e:errors.append('Unreadable CSV '+key+': '+str(e));continue
  counts[key]=len(rows)
  if len(rows)!=n:errors.append(f'{key}: expected {n}, observed {len(rows)}')
  table[key]=rows
 if len(table)==len(CORE):
  if any(x.get('evidence_class')!='A1_FULL_PRIMARY_VERIFIED' for x in table['data/literature/source_references.csv']):errors.append('Not all 122 entries are A1 verified')
  uni=table['screening/composition_space/candidate_universe.csv']
  pred=table['screening/predictions/candidate_predictions.csv']
  ids={x['candidate_id'] for x in uni};pids={x['candidate_id'] for x in pred}
  if len(ids)!=38325 or ids!=pids:errors.append('Universe/prediction identifier set mismatch')
  if sum(x.get('in_122_training_data','').lower() in {'0','false','no'} for x in uni)!=38291:errors.append('Unseen formula count mismatch')
  unseen=[x for x in pred if x.get('in_122_training_data','').lower() in {'0','false','no'}]
  if sum(x.get('ad_status')=='inside' for x in unseen)!=1432:errors.append('Inside-domain count mismatch')
  top={x['candidate_id'] for x in table['screening/selected_10/top100_ensemble_comparison.csv']}
  sel={x['candidate_id'] for x in table['screening/selected_10/selected_candidates.csv']}
  if len(top)!=100 or len(sel)!=10 or not sel<=top:errors.append('Top100/selected10 evidence mismatch')
  final={x['candidate_id'] for x in table['structures/finalists_5/FINALISTS.csv']}
  if len(final)!=5 or not final<=sel:errors.append('Five not subset of selected ten')
  runs=table['transport/analysis/na_participation/evidence/per_run_45.csv']
  expected={(f'F{i}',str(k),str(seed)) for i in range(1,6) for k in (600,800,1000) for seed in (20260810,20260811,20260812)}
  actual={(x.get('candidate'),x.get('temperature_K'),x.get('seed')) for x in runs}
  if expected!=actual:errors.append('45-run coverage mismatch')
  statuses=table['dft/qe_evidence/finalist_dft_status.csv']
  accepted=sum(x.get('dft_status')=='CONVERGED' for x in statuses)
  f4=[x.get('dft_status') for x in statuses if x.get('dft_finalist')=='F4']
  if accepted!=4 or f4!=['NOT_CONVERGED']:errors.append('DFT status boundary incorrect')
 # Source attribution is reconciled to the FROZEN modeling DOI groups; do not silently rewrite the original ledger.
 try:
  src=load_csv(root/'data/literature/source_references.csv')
  cross=load_csv(root/'data/literature/source_attribution_crosswalk.csv')
  targets=load_csv(root/'data/curated/analysis_dataset.csv')
  feats=load_csv(root/'ml/results/grouped_validation/analysis_features.csv')
  groups=load_csv(root/'validation/publication_group_reconciliation.csv')
  if len(cross)!=122 or len(groups)!=107:errors.append('Source attribution row-count mismatch')
  byrec={x['record_id']:x for x in cross}
  if len(byrec)!=len(cross) or {r['record_id'] for r in src}!=set(byrec):errors.append('Source attribution record IDs mismatch')
  doi_bykey={}
  for rec in src:
   item=byrec.get(rec['record_id'])
   if item is None:continue
   if any(item[k]!=rec[j] for k,j in [('composition_key','composition_key'),('conductivity_S_cm','conductivity_S_cm'),('evidence_class','evidence_class'),('archived_ledger_doi','doi')]):
    errors.append('Source provenance drift: '+rec['record_id'])
   doi_bykey.setdefault(item['composition_key'],set()).add(item['model_source_doi'])
  ft={x['composition_key']:x for x in feats}
  tr={x['composition_key']:x for x in targets}
  gp={x['composition_key']:x for x in groups}
  if len(ft)!=107 or len(tr)!=107 or len(gp)!=107:errors.append('Duplicate modeled target keys')
  for key, target in tr.items():
   dois=set(target['primary_source_dois'].split(';'))
   if dois != doi_bykey.get(key,set()) or ft[key]['primary_source_dois']!=target['primary_source_dois'] or gp[key]['frozen_model_dois']!=';'.join(sorted(dois)):
    errors.append('Frozen target DOI provenance does not reconcile: '+key)
  if sum(x['archived_ledger_doi']!=x['model_source_doi'] for x in cross)!=10:
   errors.append('Source DOI reconciliation unexpectedly changed')
 except Exception as e:errors.append('Source attribution check failed: '+repr(e))
 for pattern,expected_count in (('Figure_[0-9][0-9].png',10),('Figure_S[0-9][0-9].png',44)):
  matches=list((root/'figures').glob(pattern))
  if len(matches)!=expected_count:errors.append(f'Figures: {pattern}: expected {expected_count}, got {len(matches)}')
 manifest=root/'validation'/'SHA256SUMS.txt'
 if not manifest.is_file():errors.append('Missing validation/SHA256SUMS.txt')
 else:
  read=set()
  for row in manifest.read_text(encoding='utf-8').splitlines():
   try:s, rel=row.split('  ',1)
   except ValueError:errors.append('Malformed manifest');continue
   read.add(rel)
   if '..' in pathlib.PurePosixPath(rel).parts or rel.startswith('/'):
    errors.append('Unsafe manifest path: '+rel);continue
   p=root/rel
   if not p.is_file() or shasum(p)!=s:errors.append('Checksum mismatch or missing file: '+rel)
  present={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=manifest and not runtime_generated(p,root)}
  if read!=present:errors.append('Manifest completeness mismatch; missing '+str(len(present-read))+' extra '+str(len(read-present)))
 if any('122' in part for p in root.rglob('*') if not runtime_generated(p,root) for part in p.relative_to(root).parts):
  errors.append('Publication-facing file or directory name contains 122')

 # Independently verify all 45 deposited raw MD trajectories.
 try:
  mdroot = root/'raw_md'
  records = load_csv(mdroot/'provenance/VERIFIED_TRAJECTORY_SHA256.csv')
  expected = {(f'F{i}', k, str(seed))
              for i in range(1,6)
              for k in (600,800,1000)
              for seed in (20260810,20260811,20260812)}
  observed = set()
  listed = set()
  if len(records) != 45:
   errors.append(f'Expected 45 trajectory manifest rows, got {len(records)}')
  for row in records:
   rel = pathlib.PurePosixPath(row['dataset_member'])
   if rel.is_absolute() or '..' in rel.parts or rel.parts[0] != 'trajectories':
    errors.append('Unsafe raw MD path: '+str(rel))
    continue
   target = mdroot.joinpath(*rel.parts)
   listed.add(target.resolve())
   key = (row['finalist'], int(row['temperature_K']), row['seed_label'])
   if key in observed:
    errors.append('Duplicate raw MD manifest key: '+str(key))
   observed.add(key)
   if row['verified'] != 'PASS':
    errors.append('Raw MD source verification not PASS: '+str(rel))
   if not target.is_file():
    errors.append('Missing raw MD trajectory: '+str(rel))
   elif target.stat().st_size != int(row['bytes']) or shasum(target) != row['sha256'].lower():
    errors.append('Raw MD size/SHA-256 mismatch: '+str(rel))
  if observed != expected:
   errors.append('Raw MD finalist/temperature/seed coverage mismatch')
  actual = {x.resolve() for x in (mdroot/'trajectories').rglob('*.traj')}
  if actual != listed:
   errors.append('Raw MD files do not match manifest inventory')
  counts['raw_md_verified_trajectories'] = len(records)
 except Exception as e:
  errors.append('Raw MD trajectory verification failed: '+repr(e))

 # Privacy warnings are intentionally separate from frozen-record integrity.
 for p in root.rglob('*'):
  if runtime_generated(p,root):continue
  if p.relative_to(root).as_posix()=='validation/verify_release.py':continue
  if p.is_file() and p.suffix.lower() in {'.csv','.tsv','.txt','.py','.json','.md','.sh','.in','.env'} and p.stat().st_size<=4000000:
   try:s=p.read_text(encoding='utf-8')
   except UnicodeError:continue
   if re.search(r'/Users/[^\s"\']+|/home/[^\s"\']+|AKIA[A-Z0-9]{16}|github_pat_[A-Za-z0-9_]+',s):
    warnings.append('Local-machine path or token to review: '+p.relative_to(root).as_posix())
 # Raw trajectory integrity is verified above.
 # Public release authorization remains separate from scientific validation.

 return {'scientific_static_pass':not errors,'exact_tree_pass':not any('Root names mismatch' in x or 'subfolders' in x for x in errors),
         'checksums_pass':not any('manifest' in x.lower() or 'checksum' in x.lower() for x in errors),
         'counts':counts,'errors':errors,'privacy_warnings':warnings,
         'release_approved':False,'reason':'Source sync, raw trajectory release and author permission are separate gates'}

if __name__=='__main__':
 result=verify(pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path('.'))
 print(json.dumps(result,indent=2))
 sys.exit(0 if result['scientific_static_pass'] else 1)
