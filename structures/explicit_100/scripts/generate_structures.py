#!/usr/bin/env python3
import argparse, csv, hashlib, itertools, json, math, re
from pathlib import Path
import numpy as np
import gemmi

ARGS = argparse.ArgumentParser(description='Regenerate the 100 frozen NASICON starting structures')
ARGS.add_argument('--emit-poscar', action='store_true', help='Also regenerate optional VASP POSCAR copies')
OPTS = ARGS.parse_args()
ROOT = Path(__file__).resolve().parents[3]
SHORTLIST = ROOT / 'screening/selected_10/selected_candidates.csv'
OUT = ROOT / 'structures/explicit_100'
N_ORDERINGS = 10
SEEDS = [5101+i for i in range(N_ORDERINGS)]
# det=5 supercell chosen by brute-force shape optimization for the monoclinic parent.
# New cell lengths are ~18.06, 16.29, 20.31 A with angles ~73.30, 76.82, 74.13 deg.
SUPERCELL = np.array([[-1,-1,0],[-1,0,-2],[0,-2,-1]], dtype=int)

# 2024 refinement of monoclinic C12/c Na3Zr2Si2PO12, Z=4.
A, B, C, BETA = 15.634, 9.043, 9.230, 123.630
ASYM = [
    ('P1','T', [0.00000,0.03920,0.25000], 4),
    ('Na1','Na1',[0.25000,0.25000,0.50000], 4),
    ('Na2','Na2',[0.50000,0.89100,0.25000], 4),
    ('P2','T', [0.35690,0.11170,0.25860], 8),
    ('Zr1','M', [0.10150,0.24720,0.05390], 8),
    ('Na3','Na3',[0.83600,0.07900,0.84200], 8),
    ('O6','O', [0.08060,0.14750,0.24440], 8),
    ('O5','O', [0.44910,0.18090,0.43690], 8),
    ('O1','O', [0.14660,0.43660,0.22260], 8),
    ('O4','O', [0.38120,0.13370,0.11160], 8),
    ('O2','O', [0.43740,0.44390,0.08210], 8),
    ('O3','O', [0.25270,0.18120,0.20280], 8),
]
OX = {'Na':1,'Zr':4,'Hf':4,'Ga':3,'In':3,'Ca':2,'Y':3,'Sr':2,'Zn':2,'Si':4,'P':5,'O':-2}


def lattice_from_params(a,b,c,beta_deg):
    be = math.radians(beta_deg)
    return np.array([[a,0,0],[0,b,0],[c*math.cos(be),0,c*math.sin(be)]], dtype=float)

OLD_L = lattice_from_params(A,B,C,BETA)
NEW_L = SUPERCELL @ OLD_L
INV_M = np.linalg.inv(SUPERCELL.astype(float))


def wrap(v):
    return np.mod(v, 1.0)

def frac_close(a,b,tol=1e-7):
    d = np.mod(np.asarray(a)-np.asarray(b)+0.5,1.0)-0.5
    return np.max(np.abs(d)) < tol

def expand_site(xyz):
    pts=[]
    sg=gemmi.SpaceGroup('C 1 2/c 1')
    for op in sg.operations():
        q=np.array(op.apply_to_xyz(xyz),dtype=float)
        q=wrap(q)
        if not any(frac_close(q,p) for p in pts): pts.append(q)
    return pts

def coset_translations(M):
    inv=np.linalg.inv(M.astype(float)); reps=[]
    for n in itertools.product(range(-3,4), repeat=3):
        q=wrap(np.array(n,dtype=float)@inv)
        if not any(frac_close(q,p) for p in reps): reps.append(q)
        if len(reps)==abs(round(np.linalg.det(M))): break
    if len(reps)!=5: raise RuntimeError('Failed to find 5 coset reps')
    return reps

COSETS=coset_translations(SUPERCELL)

def to_supercell(frac):
    pts=[]
    for t in COSETS:
        # t itself is n M^-1; f M^-1 + t
        q=wrap(np.array(frac)@INV_M + t)
        pts.append(q)
    return pts

# build site pools
POOLS={'M':[],'T':[],'Na1':[],'Na2':[],'Na3':[],'O':[]}
for label,kind,xyz,mult in ASYM:
    eq=expand_site(xyz)
    if len(eq)!=mult: raise RuntimeError(f'{label} multiplicity {len(eq)} != {mult}')
    for p in eq:
        for q in to_supercell(p):
            POOLS[kind].append({'frac':q,'origin':label})

expected={'M':40,'T':60,'Na1':20,'Na2':20,'Na3':40,'O':240}
for k,n in expected.items():
    if len(POOLS[k])!=n: raise RuntimeError(f'{k}: {len(POOLS[k])} != {n}')


def parse_formula(formula):
    out={}
    for el,num in re.findall(r'([A-Z][a-z]?)([0-9]*\.?[0-9]*)', formula):
        out[el]=out.get(el,0.0)+(float(num) if num else 1.0)
    return out

def f20(x):
    n=int(round(x*20))
    if abs(n/20-x)>1e-7: raise ValueError(f'{x} not representable in 20 FU')
    return n

def pbc_distance(frac1, frac2, lattice):
    d=np.asarray(frac1)-np.asarray(frac2)
    best=1e9
    for s in itertools.product((-1,0,1), repeat=3):
        v=(d+np.array(s))@lattice
        best=min(best,float(np.linalg.norm(v)))
    return best

def cell_params(L):
    lens=np.linalg.norm(L,axis=1)
    def ang(i,j):
        co=np.dot(L[i],L[j])/(lens[i]*lens[j])
        return math.degrees(math.acos(max(-1,min(1,co))))
    return (*lens,ang(1,2),ang(0,2),ang(0,1))

def write_cif(path, atoms, title):
    a,b,c,alpha,beta,gamma=cell_params(NEW_L)
    lines=[f'data_{title}',"_symmetry_space_group_name_H-M \'P 1\'",'_symmetry_Int_Tables_number 1',
           f'_cell_length_a {a:.8f}',f'_cell_length_b {b:.8f}',f'_cell_length_c {c:.8f}',
           f'_cell_angle_alpha {alpha:.8f}',f'_cell_angle_beta {beta:.8f}',f'_cell_angle_gamma {gamma:.8f}',
           'loop_','_atom_site_label','_atom_site_type_symbol','_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z','_atom_site_occupancy']
    counts={}
    for el,f,meta in atoms:
        counts[el]=counts.get(el,0)+1
        lines.append(f'{el}{counts[el]} {el} {f[0]:.10f} {f[1]:.10f} {f[2]:.10f} 1.0')
    path.write_text('\n'.join(lines)+'\n')

def write_poscar(path, atoms, title):
    # group by element, preserving canonical element order
    order=['Na','Zr','Hf','Ga','In','Ca','Y','Sr','Zn','Si','P','O']
    groups={e:[] for e in order}
    for el,f,meta in atoms: groups.setdefault(el,[]).append(f)
    elems=[e for e in order if groups.get(e)]
    lines=[title,'1.0']+[f'{v[0]:.12f} {v[1]:.12f} {v[2]:.12f}' for v in NEW_L]
    lines += [' '.join(elems),' '.join(str(len(groups[e])) for e in elems),'Direct']
    for e in elems:
        for f in groups[e]: lines.append(f'{f[0]:.12f} {f[1]:.12f} {f[2]:.12f}')
    path.write_text('\n'.join(lines)+'\n')

def sha256(path):
    h=hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()

# source template record
OUT.mkdir(parents=True,exist_ok=True)
for sub in (['cif','occupation_maps','qc','source'] + (['poscar'] if OPTS.emit_poscar else [])):(OUT/sub).mkdir(exist_ok=True)

# write parent asymmetric CIF with disorder for provenance
parent=OUT/'source'/'PARENT_C2C_REFINEMENT_ASYMMETRIC.cif'
parent.write_text(f'''data_NZSP_C2c_refinement\n_symmetry_space_group_name_H-M 'C 1 2/c 1'\n_symmetry_Int_Tables_number 15\n_cell_length_a {A}\n_cell_length_b {B}\n_cell_length_c {C}\n_cell_angle_alpha 90\n_cell_angle_beta {BETA}\n_cell_angle_gamma 90\nloop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\nP1 P 0.00000 0.03920 0.25000 0.33\nSi1 Si 0.00000 0.03920 0.25000 0.67\nP2 P 0.35690 0.11170 0.25860 0.33\nSi2 Si 0.35690 0.11170 0.25860 0.67\nZr1 Zr 0.10150 0.24720 0.05390 1.0\nNa1 Na 0.25000 0.25000 0.50000 0.81\nNa2 Na 0.50000 0.89100 0.25000 1.0\nNa3 Na 0.83600 0.07900 0.84200 0.60\nO6 O 0.08060 0.14750 0.24440 1.0\nO5 O 0.44910 0.18090 0.43690 1.0\nO1 O 0.14660 0.43660 0.22260 1.0\nO4 O 0.38120 0.13370 0.11160 1.0\nO2 O 0.43740 0.44390 0.08210 1.0\nO3 O 0.25270 0.18120 0.20280 1.0\n''')

with SHORTLIST.open() as f: candidates=list(csv.DictReader(f))
registry=[]; qcrows=[]; seen={}
for c in candidates:
    cid=c['candidate_id']; formula=c['composition']; comp=parse_formula(formula)
    counts={el:f20(v) for el,v in comp.items()}
    # hard stoichiometry checks
    assert counts.get('O')==240 and counts.get('Si',0)+counts.get('P',0)==60
    mels=[e for e in counts if e not in {'Na','Si','P','O'}]
    assert sum(counts[e] for e in mels)==40
    assert counts['Na'] in range(60,81)
    charge=sum(OX[e]*n for e,n in counts.items())
    if charge!=0: raise RuntimeError(f'{formula} supercell charge {charge}')
    # host = largest M count; others are dopants
    host=max(mels,key=lambda e:counts[e]); dopants=[e for e in sorted(mels) if e!=host]
    for oi,seed in enumerate(SEEDS, start=1):
        rng=np.random.default_rng(seed)
        # M assignment
        mperm=rng.permutation(40); m_species=[host]*40; cursor=0
        for el in dopants:
            for idx in mperm[cursor:cursor+counts[el]]: m_species[int(idx)]=el
            cursor += counts[el]
        # T assignment: P assigned first to a seeded random subset, remainder Si
        tperm=rng.permutation(60); t_species=['Si']*60
        for idx in tperm[:counts['P']]: t_species[int(idx)]='P'
        # Na occupancy: Na2 fully occupied. Remaining distributed according to scaled parent Na1/Na3 occupancies.
        rem=counts['Na']-20
        base=20*0.81+40*0.60
        scale=rem/base
        n1=min(20,int(round(20*0.81*scale)))
        n3=rem-n1
        if n3>40:
            n3=40; n1=rem-40
        if n1<0 or n1>20 or n3<0 or n3>40: raise RuntimeError('Na allocation')
        na1_sel=set(int(x) for x in rng.permutation(20)[:n1])
        na3_sel=set(int(x) for x in rng.permutation(40)[:n3])
        atoms=[]
        for i,s in enumerate(POOLS['M']): atoms.append((m_species[i],s['frac'],{'pool':'M','index':i,'origin':s['origin']}))
        for i,s in enumerate(POOLS['T']): atoms.append((t_species[i],s['frac'],{'pool':'T','index':i,'origin':s['origin']}))
        for i,s in enumerate(POOLS['Na2']): atoms.append(('Na',s['frac'],{'pool':'Na2','index':i,'origin':s['origin']}))
        for i,s in enumerate(POOLS['Na1']):
            if i in na1_sel: atoms.append(('Na',s['frac'],{'pool':'Na1','index':i,'origin':s['origin']}))
        for i,s in enumerate(POOLS['Na3']):
            if i in na3_sel: atoms.append(('Na',s['frac'],{'pool':'Na3','index':i,'origin':s['origin']}))
        for i,s in enumerate(POOLS['O']): atoms.append(('O',s['frac'],{'pool':'O','index':i,'origin':s['origin']}))
        # exact formula check from atoms
        obs={}
        for el,_,_ in atoms: obs[el]=obs.get(el,0)+1
        if obs!=counts:
            raise RuntimeError(f'{cid} {oi} observed {obs} expected {counts}')
        # occupation fingerprint
        fp_payload={'M':m_species,'T':t_species,'Na1':sorted(na1_sel),'Na3':sorted(na3_sel)}
        fp=hashlib.sha256(json.dumps(fp_payload,sort_keys=True).encode()).hexdigest()
        if fp in seen.setdefault(cid,set()): raise RuntimeError(f'duplicate ordering {cid}')
        seen[cid].add(fp)
        sid=f'{cid}_ORD{oi:02d}'
        cif=OUT/'cif'/f'{sid}.cif'; pos=OUT/'poscar'/f'{sid}.vasp'; omap=OUT/'occupation_maps'/f'{sid}.json'
        write_cif(cif,atoms,sid)
        if OPTS.emit_poscar: write_poscar(pos,atoms,sid)
        omap.write_text(json.dumps({'structure_id':sid,'candidate_id':cid,'formula':formula,'formula_counts_20fu':counts,'seed':seed,'supercell_matrix':SUPERCELL.tolist(),'host_M':host,'M_species':m_species,'T_species':t_species,'Na1_occupied_indices':sorted(na1_sel),'Na2_all_occupied':True,'Na3_occupied_indices':sorted(na3_sel),'fingerprint_sha256':fp},indent=2)+'\n')
        # QC distances: sample exact minimum via 27 neighbor images using KDTree
        from scipy.spatial import cKDTree
        cart=np.array([f@NEW_L for _,f,_ in atoms])
        shifts=np.array([i*NEW_L[0]+j*NEW_L[1]+k*NEW_L[2] for i,j,k in itertools.product((-1,0,1),repeat=3)])
        rep=np.vstack([cart+s for s in shifts]); tree=cKDTree(rep)
        # query 2 nearest because self at zero is present in central replica
        dists,_=tree.query(cart,k=2)
        mind=float(np.min(dists[:,1]))
        # species-specific dopant separation if >1 dopant atom
        dop_indices=[i for i,(el,_,_) in enumerate(atoms) if el in dopants]
        min_dop=None
        if len(dop_indices)>1:
            min_dop=min(pbc_distance(atoms[i][1],atoms[j][1],NEW_L) for ii,i in enumerate(dop_indices) for j in dop_indices[ii+1:])
        registry.append({'structure_id':sid,'candidate_id':cid,'formula':formula,'ordering_id':f'ORD{oi:02d}','seed':seed,'template_id':'NZSP_C2c_2024_refinement','supercell_det':5,'formula_units':20,'atom_count':len(atoms),'occupation_map_path':str(omap.relative_to(ROOT)),'input_cif':str(cif.relative_to(ROOT)),'input_poscar':str(pos.relative_to(ROOT)),'status':'GENERATED_QC_PASS' if mind>1.2 else 'QC_REVIEW','ordering_fingerprint_sha256':fp,'cif_sha256':sha256(cif)})
        qcrows.append({'structure_id':sid,'candidate_id':cid,'ordering_id':f'ORD{oi:02d}','atom_count':len(atoms),'net_formal_charge':charge,'Na_total':counts['Na'],'Na1_occupied':n1,'Na2_occupied':20,'Na3_occupied':n3,'M_host':host,'dopant_counts':';'.join(f'{e}:{counts[e]}' for e in dopants),'Si_count':counts['Si'],'P_count':counts['P'],'O_count':counts['O'],'min_pair_distance_A':mind,'min_dopant_dopant_distance_A':'' if min_dop is None else min_dop,'unique_ordering_fingerprint':True,'stoichiometry_exact':True,'qc_status':'PASS' if mind>1.2 else 'REVIEW'})

# write outputs
reg_path=OUT/'structure_registry.csv'; qc_path=OUT/'qc'/'structure_generation_qc.csv'
# Frozen publication registry: 11 fields. Extended values remain in occupation maps/QC.
archived_keys = ['structure_id','candidate_id','formula','ordering_id','seed','template_id',
                 'occupation_map_path','input_cif','generated_cif','status','notes']
archived_registry = [{k: (r['input_cif'] if k=='generated_cif' else
                         '20-FU exact-stoichiometry equal-screen ordering; see structures/README.md.' if k=='notes'
                         else r[k]) for k in archived_keys} for r in registry]
for path,rows in [(reg_path,archived_registry),(qc_path,qcrows)]:
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()), lineterminator=('\n' if path == reg_path else '\r\n')); w.writeheader(); w.writerows(rows)

# summary
summary={'n_candidates':len(candidates),'orderings_per_candidate':N_ORDERINGS,'total_structures':len(registry),'formula_units_per_structure':20,'supercell_matrix':SUPERCELL.tolist(),'supercell_det':int(round(np.linalg.det(SUPERCELL))),'new_lattice_A':NEW_L.tolist(),'new_cell_parameters':cell_params(NEW_L),'all_qc_pass':all(r['qc_status']=='PASS' for r in qcrows),'min_pair_distance_A_global':min(r['min_pair_distance_A'] for r in qcrows),'atom_count_range':[min(r['atom_count'] for r in qcrows),max(r['atom_count'] for r in qcrows)]}
(OUT/'STRUCTURE_GENERATION_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
