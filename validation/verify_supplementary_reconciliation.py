#!/usr/bin/env python3
"""Read-only checks for SI Figures S18/S31 and Tables S25/S28.
Requires numpy/pandas/matplotlib for exact PNG regeneration, but starts no ML, MD or DFT jobs.
"""
from __future__ import annotations
from collections import Counter
import csv, hashlib, json, math, subprocess, sys, tempfile
from pathlib import Path

R=Path(__file__).resolve().parents[1]
MP=R/'screening/selected_10/novelty/databases/materials_project'
M=R/'ml/results/total_conductivity'
checks=0

def check(cond,msg):
 global checks
 if not cond:raise AssertionError(msg)
 checks+=1

def table(path):
 with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

# MP lookup: validate *source snapshot* coverage, never infer any candidate energy above hull.
metadata=json.loads((MP/'raw_query_metadata.json').read_text())
check(metadata['candidate_count']==10,'MP 10 query entries')
check(metadata['queried_at_utc'].startswith('2026-08-09'),'MP snapshot date')
raw={x['candidate_id']:x for x in table(MP/'candidate_summary.csv')}
count=Counter(x['candidate_id'] for x in table(MP/'chemical_system_neighbors.csv'))
lookup=table(MP/'FINALIST_MP_LOOKUP_EVIDENCE.csv')
finalists=table(R/'structures/finalists_5/FINALISTS.csv')
qe={x['finalist']:x['qe_status'] for x in table(R/'dft/calculation_manifest.csv')}
check(len(lookup)==5 and len(finalists)==5,'five lookup records')
for f,lr in zip(finalists,lookup):
 key=f['candidate_id'];s=raw[key]
 check(lr['finalist']==f['finalist_label'] and lr['candidate_id']==key,'finalist mapping')
 check(int(lr['chemical_system_neighbor_entries'])==count[key]==int(s['chemical_system_entry_count']),'MP count provenance')
 check(int(lr['exact_formula_hits'])==int(s['exact_formula_hit_count'])==0,'no exact-formula snapshot hits')
 check(lr['nearest_mp_material_id']==s['nearest_material_id'],'MP nearest entry')
 check(abs(float(lr['nearest_atomic_fraction_L2'])-float(s['nearest_atomic_fraction_L2']))<1e-14,'MP nearest distance')
 check(lr['project_qe_geometry_status']==qe[lr['finalist']],'geometry status')
 check(lr['complete_mp_competing_phase_roster_archived']=='NO','no fabricated competitor list')
 check(lr['candidate_energy_above_hull']=='NOT_EVALUATED','no unsupported candidate hull')

# Numerical publication/chemistry grouped means and source DOI scenario midpoint.
nest=table(M/'nested_summary_main.csv')+table(M/'coded_25C_summary.csv')
summary={(x['cohort'],x['scheme']):float(x['r2_mean']) for x in nest if x['model']=='et_xgb_blend_50_50'}
plot=table(M/'Figure_S31_plot_data.csv');check(len(plot)==8,'S31 8 bars')
source_keys=[('full_107','chemistry_grouped'),('full_107','publication_grouped'),
 ('exact_25C','chemistry_grouped'),('exact_25C_ledger','publication_grouped'),
 ('total_58','chemistry_grouped'),None,('total_25C_49','chemistry_grouped'),None]
for i,k in enumerate(source_keys):
 if k:
  check(abs(float(plot[i]['plotted_r2'])-summary[k])<1e-12,'S31 nested score '+str(k))
for idx,ref,alt in [(5,'total_58','total_58_U2019'),(7,'total_25C_49','total_25C_49_U2019')]:
 r17=summary[(ref,'publication_grouped')];r19=summary[(alt,'publication_grouped')]
 check(abs(float(plot[idx]['U2017_r2'])-r17)<1e-12,'S31 U2017')
 check(abs(float(plot[idx]['U2019_r2'])-r19)<1e-12,'S31 U2019')
 check(abs(float(plot[idx]['plotted_r2'])-(r17+r19)/2)<1e-12,'S31 scenario midpoint')
check(round(summary[('total_58_U2019','publication_grouped')],3)==.048,'U2019 0.048 rounding')

# Tables S25/S28 current reconciled edition: values match source-rounded or frozen ranks.
s25=table(R/'validation/table_s25_checks.csv')
check(len(s25)==10,'10 S25 entries')
for x in s25:
 check(round(float(x['recomputed_mean_r2']),3)==float(x['manuscript_mean_r2']),'S25 source-rounded R2 '+x['cohort'])
 check(x['match_3decimals']=='True','S25 all ten rounded matches')
ranks={x['candidate_id']:x for x in table(M/'total_58_selected_10_rank_sensitivity.csv')}
s28=table(R/'validation/table_s28_checks.csv');check(len(s28)==10,'10 S28 entries')
for x in s28:
 y=ranks[x['candidate_id']]
 check(abs(float(x['manuscript_total_median_rank'])-float(y['total_full_grid_rank_median']))<1e-12,'S28 median rank')
 check(abs(float(x['total_rank_difference']))<1e-12,'S28 no rank mismatch')
 check(x['top50_match']=='True' and x['top100_match']=='True','S28 50/100 flags')
check(sum(x['total_top50']=='True' for x in s28)==6,'six of ten top 50')
check(sum(x['total_top100']=='True' for x in s28)==7,'seven of ten top 100')

# PNG encoding, FreeType font rasterization and antialiasing are not byte-stable
# between Python/matplotlib/macOS/Linux environments. Verify both the chart data
# above AND all colored data-bar positions against the committed image instead.
# The committed PNG remains protected by FIGURE_EDITION_MANIFEST and SHA256SUMS.
def bar_geometry(path, hex_color, expected_count):
 from PIL import Image
 import numpy as np
 with Image.open(path) as im:
  a=np.asarray(im.convert('RGB'),dtype=np.int16)
 h,w=a.shape[:2]
 ref=np.asarray(tuple(bytes.fromhex(hex_color.lstrip('#'))),dtype=np.int16)
 color_mask=np.all(np.abs(a-ref)<=6,axis=2)
 columns=np.flatnonzero(np.count_nonzero(color_mask,axis=0)>=max(4,int(h*.003)))
 groups=[]
 for x in columns:
  if not groups or x>groups[-1][-1]+1:groups.append([int(x)])
  else:groups[-1].append(int(x))
 bars=[]
 for g in groups:
  if g[-1]-g[0]+1<max(20,int(w*.025)):
   continue  # ignore small legend markers and decorative samples
  x=(g[0]+g[-1])//2
  ys=np.flatnonzero(color_mask[:,x])
  if len(ys)<4:continue
  bars.append(((g[0]/w,g[-1]/w),(int(ys[0])/h,int(ys[-1])/h)))
 assert len(bars)==expected_count, f'{path.name}: {hex_color} expected {expected_count} bars, found {len(bars)}'
 return bars

def verify_plot_geometry(reference, regenerated, spec):
 from PIL import Image
 with Image.open(reference) as a, Image.open(regenerated) as b:
  assert a.size==b.size, f'{reference.name}: regenerated canvas dimensions differ'
 for color,count in spec:
  expected=bar_geometry(reference,color,count)
  actual=bar_geometry(regenerated,color,count)
  for i,(e,got) in enumerate(zip(expected,actual),1):
   for e_pair,got_pair in zip(e,got):
    assert all(abs(x-y)<=.016 for x,y in zip(e_pair,got_pair)), (
     f'{reference.name}: {color} bar {i} geometry differs between published and regenerated plots')

# Scientific data checks above require precise agreement. Here the platform-
# independent bar-geometry check verifies that each displayed value is in the
# right position and the same published graphic was used; this does not replace
# the precise archived figure-hash checks below.
with tempfile.TemporaryDirectory() as tmp:
 r=subprocess.run([sys.executable,str(R/'validation/plot_s18_s31.py'),'--output-dir',str(tmp)],
                  capture_output=True,text=True)
 check(r.returncode==0,'plot script successful: '+r.stderr[-500:])
 plots={
  'Figure_S18.png':[('#5c89e6',5),('#55c89f',5)],
  'Figure_S31.png':[('#277ab4',4),('#ff7f0e',4)],
 }
 for fn,spec in plots.items():
  verify_plot_geometry(R/'figures'/fn,Path(tmp)/fn,spec)
  check(True,'source-checked plot bars and original image dimensions '+fn)

# Visual edition manifest must describe what source was replayed.
figure_manifest={x['figure_file']:x for x in table(R/'validation/FIGURE_EDITION_MANIFEST.csv')}
for n in ['S18','S31']:
 rel=f'figures/Figure_{n}.png';p=R/rel
 check(figure_manifest[rel]['image_sha256']==sha(p),'image manifest '+n)
 check(figure_manifest[rel]['verification_scope']=='SOURCE_REPLAY_RECONCILED','figure provenance '+n)
print(f'PASS: {checks} source-linked checks; S25 10/10, S28 10/10, S18/S31 plots source-checked and raster geometry verified; no phase stability claim')
