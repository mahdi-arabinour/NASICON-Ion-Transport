#!/usr/bin/env python3
"""Read-only J09/J10 audit of the frozen atom-force rows and QE output markers.

No CHGNet/QE/MD packages are imported, and no scientific computation is launched.
"""
import csv, hashlib, json, math, re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'j09_j10_20261026' / 'evidence'
FRC = ROOT / 'validation' / 'force' / 'results'
QE = ROOT / 'dft' / 'qe_evidence'
MEV_PER_RY = 13605.693122994


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, sep='\t'):
    with path.open(newline='') as f:
        return list(csv.DictReader(f, delimiter=sep))


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def approx(actual, expected, tol=2e-11):
    if not math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol):
        raise AssertionError(f'Archived quantity differs: {actual} vs {expected}')


def audit_force():
    source_files = []
    source = FRC / 'snapshot_force_metrics.tsv'
    snapshot = load(source)
    assert len(snapshot) == 12
    source_files.append(source)
    composition = load(FRC / 'composition_force_metrics.tsv')
    source_files.append(FRC / 'composition_force_metrics.tsv')
    source_files.append(FRC / 'seed_force_metrics.tsv')
    atoms_by_group = defaultdict(list)
    all_rows = []
    results = []
    max_error = (0.0, None)
    combos = set()
    for record in snapshot:
        run = record['run_id']
        candidate, seed = record['candidate'], record['seed']
        frame = int(record['frame_index'])
        combos.add((candidate,seed,frame))
        raw = FRC / 'raw_forces' / (run + '_forces.tsv')
        assert raw.is_file(), raw
        source_files.append(raw)
        rows = load(raw)
        assert len(rows) == int(record['natoms'])
        assert len([r for r in rows if r['element']=='Na']) == int(record['na_atoms'])
        flat = []
        na_flat = []
        dot = square1 = square2 = 0.0
        atom_norms=[]
        for r in rows:
            d = [float(r['delta_f'+coord+'_eV_per_A']) for coord in 'xyz']
            c = [float(r['chgnet_f'+coord+'_eV_per_A']) for coord in 'xyz']
            q = [float(r['dft_f'+coord+'_eV_per_A']) for coord in 'xyz']
            for x,y,delta in zip(c,q,d):
                approx(x-y,delta,tol=1e-10)
                dot += x*y
                square1 += x*x
                square2 += y*y
            norm = math.sqrt(sum(x*x for x in d))
            approx(norm,float(r['delta_vector_norm_eV_per_A']),tol=1e-10)
            if norm > max_error[0]:
                max_error = (norm, (candidate,seed,frame,r['element'],int(r['atom_index_1based'])))
            atom_norms.append(norm)
            flat.extend(d)
            if r['element']=='Na': na_flat.extend(d)
            atoms_by_group[(candidate,r['element'])].append((d,norm))
            all_rows.append((candidate,seed,r['element'],d,norm))
        def err(v):
            return (sum(abs(x) for x in v)/len(v),math.sqrt(sum(x*x for x in v)/len(v)))
        mae,rmse=err(flat)
        na_mae,na_rmse=err(na_flat)
        cosine=dot/math.sqrt(square1*square2)
        metrics={'all_component_mae_eV_per_A':mae,'all_component_rmse_eV_per_A':rmse,'na_component_mae_eV_per_A':na_mae,'na_component_rmse_eV_per_A':na_rmse,'global_flattened_cosine':cosine,'max_atom_vector_error_eV_per_A':max(atom_norms)}
        for key,calc in metrics.items(): approx(calc,record[key])
        results.append({'candidate':candidate,'seed':seed,'time_ps':record['absolute_time_ps'],'natoms':len(rows),'all_component_mae':f'{mae:.9f}','Na_component_mae':f'{na_mae:.9f}','max_atom_vector_error':f'{max(atom_norms):.9f}'})
    assert {k[0] for k in combos}=={'F2','F3'}
    assert {k[1] for k in combos}=={'20260811','20260812'}
    assert {k[2] for k in combos}=={500,750,1000}
    assert len(combos)==12
    # Mean of two independent seed means; three snapshots per seed are not independent materials.
    for candidate in ('F2','F3'):
        for row in composition:
            if row['candidate'] != candidate:continue
            metric=row['metric']
            vals=[]
            for seed in ('20260811','20260812'):
                a=[float(x[metric]) for x in snapshot if x['candidate']==candidate and x['seed']==seed]
                assert len(a)==3
                mu=sum(a)/len(a)
                approx(mu,row[f'seed{seed}_mean'])
                vals.append(mu)
            approx(sum(vals)/2,row['composition_mean'])
            approx(abs(vals[0]-vals[1])/math.sqrt(2),row['sample_sd_across_seed_means'])
    species=[]
    for (cand,element),vals in sorted(atoms_by_group.items()):
        comps = [q for delta,_ in vals for q in delta]
        norms = sorted(norm for _,norm in vals)
        index = math.ceil(0.95*len(norms))-1
        species.append({'candidate':cand,'element':element,'atomic_rows_across_6_frames':len(vals),'component_mae_eV_per_A':f'{sum(abs(x) for x in comps)/len(comps):.9f}','p95_atom_vector_error_eV_per_A':f'{norms[index]:.9f}','max_atom_vector_error_eV_per_A':f'{norms[-1]:.9f}'})
    write_csv('J09_FORCE_SNAPSHOT_RECOMPUTE.csv',results)
    write_csv('J09_FORCE_ELEMENT_DIAGNOSTICS.csv',species)
    return {'snapshots':len(combos),'independent_seed_trajectories':4,'timepoints_ps':[10,15,20],'max_atom_vector_error_eV_per_A':max_error[0],'max_error_case':max_error[1],'species':species,'files':source_files}


def audit_qe():
    mapping = {
        'F1':'F1/vc_relax_converged',
        'F2':'F2/final/F2_final_common_vc_relax_CORRECT',
        'F3':'F3/vc_relax_converged',
        'F5':'F5/vc_relax_converged',
    }
    files=[]; rows=[]
    for finalist,rel in mapping.items():
        inp=QE/(rel+'.in'); out=QE/(rel+'.out')
        files.extend([inp,out])
        it=inp.read_text(errors='replace'); ot=out.read_text(errors='replace')
        assert re.search(r"calculation\s*=\s*['\"]vc-relax",it,re.I)
        for key,target in (('ecutwfc',70),('ecutrho',560)):
            m=re.search(key+r'\s*=\s*(\d+(?:\.\d+)?)',it,re.I)
            assert m and float(m.group(1))==target
        assert re.search(r'K_POINTS\s+gamma',it,re.I)
        assert 'bfgs converged in' in ot and 'End of BFGS Geometry Optimization' in ot and 'JOB DONE.' in ot
        warnings=ot.count('SCF correction compared to forces is large')
        finalpress=re.findall(r'\bP=\s*(-?\d+(?:\.\d+)?)',ot)
        finalforce=re.findall(r'Total force\s*=\s*(\d+(?:\.\d+)?)',ot)
        nat=re.search(r'\bnat\s*=\s*(\d+)',it)
        assert nat and warnings>=1 and finalforce and finalpress
        rows.append({'candidate':finalist,'atoms':int(nat.group(1)),'ecutwfc_Ry':70,'ecutrho_Ry':560,'kpoint':'Gamma','BFGS_accepted':True,'job_done':True,'SCF_force_correction_warnings':warnings,'last_reported_total_force_Ry_per_bohr':finalforce[-1],'last_reported_pressure_kbar':finalpress[-1]})
    assert [r['atoms'] for r in rows]==[409,409,406,408]
    f4path=QE/'F4'
    assert f4path.is_dir()
    # A non-converged candidate is never included in the accepted-QE rows.
    inp_gamma=QE/'F3_kpoint/gamma/F3_gamma.scf.in'
    inp_dense=QE/'F3_kpoint/k222/F3_k222_backend.scf.in'
    gamma=QE/'F3_kpoint/gamma/F3_gamma.scf.out'
    dense=QE/'F3_kpoint/k222/F3_k222_backend.scf.out'
    files.extend([inp_gamma,inp_dense,gamma,dense])
    def e(path):
        t=path.read_text(errors='replace')
        vals=re.findall(r'^!\s+total energy\s*=\s*(-?\d+\.\d+)\s+Ry',t,re.M)
        assert vals and 'convergence has been achieved' in t
        return float(vals[-1]),t
    ge,gt=e(gamma); de,dt=e(dense)
    assert 'JOB DONE.' in gt
    assert 'No space left on device' in dt and 'JOB DONE.' not in dt
    delta=abs(ge-de)*MEV_PER_RY/406
    approx(delta,0.0110635,tol=0.0001)
    write_csv('J10_QE_OUTPUT_RECHECK.csv',rows)
    return {'accepted':rows,'F4_accepted':False,'F3_gamma_Ry':ge,'F3_2x2x2_Ry':de,'F3_delta_meV_atom':delta,'F3_2x2x2_electronic_SCf_converged':True,'F3_2x2x2_clean_termination':False,'F3_2x2x2_atoms':406,'files':files}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    force=audit_force();qe=audit_qe()
    sources=sorted(set(force.pop('files')+qe.pop('files')))
    index=[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in sources]
    write_csv('J09_J10_PROTECTED_SOURCE_SHA256.csv',index)
    data={'J09':force,'J10':qe,'note':'Read-only audits of archived force/QE rows. No new physics simulations. Retained evidence does not establish full MLIP transport fidelity or QE numerical convergence.'}
    (OUT/'J09_J10_AUDIT_SUMMARY.json').write_text(json.dumps(data,indent=2)+'\n')
    print('PASS: 12 archived force snapshots recomputed; four QE-relaxation logs parsed; F3 fixed-geometry k-point electronic sensitivity verified')
    print('max atom-vector error:',force['max_atom_vector_error_eV_per_A'],force['max_error_case'])
    print('F3 single-point k sensitivity:',qe['F3_delta_meV_atom'],'meV/atom; dense job clean:',qe['F3_2x2x2_clean_termination'])
    for r in force['species']:
        print('force species',r['candidate'],r['element'],'N=',r['atomic_rows_across_6_frames'],'MAE=',r['component_mae_eV_per_A'])
    for r in qe['accepted']:
        print('QE',r['candidate'],'last total force',r['last_reported_total_force_Ry_per_bohr'],'warnings',r['SCF_force_correction_warnings'])

if __name__=='__main__':
    main()
