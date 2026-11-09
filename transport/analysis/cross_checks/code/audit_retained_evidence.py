#!/usr/bin/env python3
"""Read-only R07/R10/R15 audits of archived scientific outputs. No atomistic reruns."""
from pathlib import Path
import csv, json, re, hashlib, statistics, sys
from collections import Counter

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'transport/analysis/cross_checks'
MEV_PER_RY=13605.693122994

def rows(rel):
    with (ROOT/rel).open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def save_rows(name,data,cols):
    with (OUT/'results'/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(data)
def ensure(condition,message):
    if not condition:raise AssertionError(message)

def audit_r07():
    summary=rows('chgnet/static/results/candidate_ordering_summary.csv')
    relax=rows('chgnet/static/results/relaxation_summary.csv')
    structural=rows('structures/explicit_100/qc/structure_generation_qc.csv')
    ensure(len(summary)==10 and len(relax)==100 and len(structural)==100,'Incorrect frozen 100-ordering cohort')
    qs={r['structure_id']:r for r in structural}
    ensure(len(qs)==100,'Nonunique structure IDs in QC')
    bycomp={r['candidate_id']:[x for x in relax if x['candidate_id']==r['candidate_id']] for r in summary}
    ensure(len(bycomp)==10 and all(len(v)==10 for v in bycomp.values()),'Not 10 orderings per composition')
    status=Counter(r['relax_status'] for r in relax)
    ensure(status==Counter({'CONVERGED_QC_PASS':92,'CONVERGED_QC_REVIEW':7,'MAX_STEPS_QC_PASS':1}),'Relaxation status changed')
    for r in relax:
        ensure(qs[r['structure_id']]['qc_status']=='PASS','Historical structure generation failed QC')
        ensure(r['status']=='GENERATED_QC_PASS','Non-QC-pass initial structure')
        ensure(r['relax_status'] in status,'Unrecognized relaxation status')
    table=[]
    for cand in summary:
        grp=bycomp[cand['candidate_id']]
        strict=[r for r in grp if r['relax_status']=='CONVERGED_QC_PASS']
        review=[r for r in grp if r['relax_status']=='CONVERGED_QC_REVIEW']
        maxsteps=[r for r in grp if r['relax_status']=='MAX_STEPS_QC_PASS']
        energies=[float(r['energy_eV_atom']) for r in strict]
        ensure(len(strict)==int(cand['n_converged_qc_pass']),'Strict pass mismatch')
        best=min(energies)
        expected=float(cand['best_energy_eV_atom_within_composition'])
        ensure(abs(best-expected)<1e-9,'Best energy disagree')
        spread=(max(energies)-min(energies))*1000
        ensure(abs(spread-float(cand['ordering_spread_meV_atom_within_composition']))<1e-8,'Spread disagree')
        best_order=next(r['ordering_id'] for r in strict if abs(float(r['energy_eV_atom'])-best)<1e-10)
        ensure(best_order==cand['best_ordering_id_within_composition'],'Best order mismatch')
        table.append(dict(candidate_id=cand['candidate_id'],formula=cand['formula'],n_generated=len(grp),strict_converged_qc_pass=len(strict),converged_qc_review=len(review),max_steps_qc_pass=len(maxsteps),energy_spread_meV_atom=f'{spread:.4f}',n_strict_within_10meV=sum(1 for x in energies if (x-best)*1000<10),best_ordering=best_order))
    ensure(sum(int(x['strict_converged_qc_pass']) for x in table)==92,'R07 strict cohort mismatch')
    save_rows('R07_CONFIG_STATUS_AND_SPREAD.csv',table,list(table[0]))
    return {'n_compositions':10,'n_orderings':100,'generation_qc_pass':100,'relaxation_status_counts':dict(status),'strict_converged_qc_pass':92,'energy_spread_range_meV_atom':[min(float(x['energy_spread_meV_atom']) for x in table),max(float(x['energy_spread_meV_atom']) for x in table)],'table':table,'limit':'Within-composition CHGNet energies only; finite seed sample does not establish disordered free energies, thermodynamic phase stability or candidate-level uncertainty bounds.'}

def audit_r10():
    ev=ROOT/'dft/qe_evidence'
    mapping={'F1':'F1/vc_relax_converged', 'F2':'F2/final/F2_final_common_vc_relax_CORRECT','F3':'F3/vc_relax_converged','F5':'F5/vc_relax_converged'}
    table=[]
    for f,path in mapping.items():
        inp=(ev/(path+'.in')).read_text(errors='replace')
        out=(ev/(path+'.out')).read_text(errors='replace')
        ensure('bfgs converged in' in out and 'End of BFGS Geometry Optimization' in out and 'JOB DONE.' in out, f+' not BFGS accepted')
        ensure(re.search(r'ecutwfc\s*=\s*70\.0',inp,re.I) and re.search(r'ecutrho\s*=\s*560\.0',inp,re.I),'Non-common cutoffs '+f)
        ensure('K_POINTS gamma' in inp,'Non-gamma chosen input '+f)
        ensure("calculation" in inp and "vc-relax" in inp,'Not relax '+f)
        nat=int(re.search(r'nat\s*=\s*(\d+)',inp).group(1))
        warnings=out.count('SCF correction compared to forces is large')
        kpoints=re.findall(r'number of k points\s*=\s*(\d+)',out)
        table.append({'finalist':f,'atoms':nat,'ecutwfc_Ry':70,'ecutrho_Ry':560,'kpoint':'Gamma','status':'BFGS accepted','SCF_force_correction_warning_count':warnings,'last_QE_kpoint_count':kpoints[-1] if kpoints else 'not recorded'})
    ensure([x['atoms'] for x in table]==[409,409,406,408],'Unexpected atom counts')
    k_gamma=(ev/'F3_kpoint/gamma/F3_gamma.scf.out').read_text(errors='replace')
    k_dense=(ev/'F3_kpoint/k222/F3_k222_backend.scf.out').read_text(errors='replace')
    def e(t):
        found=re.findall(r'^!\s+total energy\s*=\s*(-?\d+\.\d+)\s+Ry',t,re.M)
        ensure(bool(found),'No final electronically converged energy')
        return float(found[-1])
    Eg,Ed=e(k_gamma),e(k_dense)
    delta=abs(Ed-Eg)*MEV_PER_RY/406
    ensure(abs(delta-0.0110635)<0.0001,'F3 k-point check altered')
    ensure('convergence has been achieved' in k_gamma and 'JOB DONE.' in k_gamma,'Gamma SCF failed')
    ensure('convergence has been achieved' in k_dense and 'No space left on device' in k_dense and 'JOB DONE.' not in k_dense,'k222 completion flags differ')
    table.append({'finalist':'F4','atoms':408,'ecutwfc_Ry':'historical attempted','ecutrho_Ry':'historical attempted','kpoint':'historical attempted','status':'NO ACCEPTED BFGS','SCF_force_correction_warning_count':'not applicable','last_QE_kpoint_count':'not applicable'})
    save_rows('R10_QE_EVIDENCE_SCOPE.csv',table,list(table[0]))
    return {'accepted_finalists':['F1','F2','F3','F5'],'not_converged':['F4'],'one_protocol_Ry':[70,560],'gamma_sampling_all_four':True,'f3_fixed_geometry_406atom_delta_meV_atom':delta,'f3_gamma_Ry':Eg,'f3_k222_Ry':Ed,'f3_k222_clean_termination':False,'table':table,'limit':'F3 single-geometry k-point electronic energy sensitivity is not force/stress/relaxation convergence, not an ecut or pseudopotential test, and is not extrapolated to other finalists.'}

def audit_r15():
    dat=rows('transport/analysis/mechanism/source_data/F2_F3_800K_displacement_heterogeneity_by_seed.csv')
    ensure(len(dat)==640,'Source lag-grid changed')
    ens=sorted({(r['candidate'],r['seed']) for r in dat})
    ensure(ens==[('F2','20260811'),('F2','20260812'),('F3','20260811'),('F3','20260812')],'Expected exactly four 800K trajectories')
    summary=[]
    for lag in (4,8,12):
        q=[r for r in dat if abs(float(r['lag_ps'])-lag)<1e-7]
        ensure(len(q)==4,'Expected four lag-specific seed rows')
        for r in q:
            summary.append({'candidate':r['candidate'],'seed':r['seed'],'lag_ps':lag,'alpha2_3D':f"{float(r['alpha2_3D']):.6f}",'fraction_displacement_gt4A':f"{float(r['fraction_r_gt_4A']):.6f}",'fraction_displacement_gt6A':f"{float(r['fraction_r_gt_6A']):.6f}",'number_of_overlapping_events':int(r['event_count'])})
        if lag in (8,12):
            for metric in ('alpha2_3D','fraction_r_gt_4A','fraction_r_gt_6A'):
                ensure(min(float(r[metric]) for r in q if r['candidate']=='F3')>max(float(r[metric]) for r in q if r['candidate']=='F2'),f'F3 vs F2 separation not consistent at lag {lag} / {metric}')
    # For the continuous lag series, overlapping time origins are NOT independent.
    lagmap={}
    for r in dat:lagmap.setdefault(round(float(r['lag_ps']),6),[]).append(r)
    separated=[lag for lag,grp in lagmap.items() if min(float(x['alpha2_3D']) for x in grp if x['candidate']=='F3')>max(float(x['alpha2_3D']) for x in grp if x['candidate']=='F2')]
    save_rows('R15_800K_TWO_SEED_DISPLACEMENT_AUDIT.csv',summary,list(summary[0]))
    return {'material':['F2','F3'],'seeds_per_material':2,'temperature_K':800,'production_ps':20,'independent_unit':'velocity seed / trajectory, not Na atoms or overlapping time origins','alpha2_full_separation_lag_range_ps':[min(separated),max(separated)],'n_tested_lags':len(lagmap),'lag_table':summary,'limit':'Observed ordering of two retained trajectories per material is descriptive; no formal significance or distinct hop-path claim; original 20260810 800K seed excluded from these specific saved descriptors.'}

def main():
    v={'R07':audit_r07(),'R10':audit_r10(),'R15':audit_r15()}
    s='\n'.join(f'{k}: {len(v[k].get("table",v[k].get("lag_table",[])))} evidence rows' for k in v)
    (OUT/'results'/'AUDIT_SUMMARY.json').write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
    print('PASS read-only audits\n'+s)
    print('R07',v['R07']['relaxation_status_counts'],v['R07']['energy_spread_range_meV_atom'])
    print('R10 F3 k-point delta meV/atom',v['R10']['f3_fixed_geometry_406atom_delta_meV_atom'])
    print('R15 robust 8/12 ps tail ordering: PASS')
if __name__=='__main__':main()
