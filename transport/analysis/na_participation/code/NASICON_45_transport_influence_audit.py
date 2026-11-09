#!/usr/bin/env python3
"""NASICON 45-trajectory sparse-mobility influence audit (archived results only).

This read-only postprocessing tests whether finite-time Na MSD and fitted tracer
D are disproportionately influenced by a few high-MSD ions. It does not
estimate new equilibrium transport properties, migration barriers, or causal
dopant effects. Top ions are selected from the SAME simulation being assessed;
removal is a sensitivity diagnostic, never a new candidate prediction.

Run:
    python NASICON_45_transport_influence_audit.py --root "$HOME/Projects/Mahdi"

Requires numpy and ase (use the existing nasicon-md-replay environment).
The raw source files are never altered. Outputs are small CSV/TXT files.
"""
import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from collections import defaultdict

try:
    import numpy as np
    from ase.io.trajectory import Trajectory
except ImportError as e:
    sys.exit('Activate nasicon-md-replay (missing dependency: ' + str(e) + ')')

LEDGER_CSV = 'campaign,source_archive,member_path,finalist,temperature_K,seed_label,member_bytes,sha256\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_610ACBF0099065DB_ORD04_600K/md.traj,F1,600,20260810,33646297,96c0ff7e93ec4305f0bfb8c92a2e17d6bbc7ab58b9397a3a878d857a65e92a90\noctober,NASICON_MD_F1_20261022.tar.gz,runs/F1_600K_seed20260811/md.traj,F1,600,20260811,33646108,5746d897d91363aaaadf279841b53485e55598b3229c11f951222566d9680b75\noctober,NASICON_MD_F1_20261022.tar.gz,runs/F1_600K_seed20260812/md.traj,F1,600,20260812,33646543,279b0e35ba188d30ae770c3c6a58fca79a7827451caa9e6a066761ee1dd9dd8b\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_screen_800K/NASICON_C_610ACBF0099065DB_ORD04_800K/md.traj,F1,800,20260810,33646100,db258d0b8ea5222fc9740987d6b26c609e69190e44a50a37cefaab24fd4db256\noctober,NASICON_MD_F1_20261022.tar.gz,runs/F1_800K_seed20260811/md.traj,F1,800,20260811,33645861,d758927321646035144d9f21e2b51cc96ba99e41fa509b0c6659b9e9bbb9ffd2\noctober,NASICON_MD_F1_20261022.tar.gz,runs/F1_800K_seed20260812/md.traj,F1,800,20260812,33646379,63c1f46b917bab2c0d3efcfd8f02728fe7770263353d0808a9ec39914f7a5fe9\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_610ACBF0099065DB_ORD04_1000K/md.traj,F1,1000,20260810,33646070,e736f27a28f9a0604ec3f9e7e9cceff187a3d4787cb7ebc0ae37ce0b3bb609f6\noctober,NASICON_MD_F1_20261022.tar.gz,runs/F1_1000K_seed20260811/md.traj,F1,1000,20260811,33646253,5aff5e27fb0149f39ad262a4bd0d98304d313e10ff324e4faf080fe0bff157e2\noctober,NASICON_MD_F1_20261022.tar.gz,runs/F1_1000K_seed20260812/md.traj,F1,1000,20260812,33645644,014c2e115742f1c1da70fb5f15e0201db03c4f9e317a826758e2889ecd29d120\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_93B191BDB2A419C1_ORD04_600K/md.traj,F2,600,20260810,33645368,b6c83d20ac5270e52379302630e78aeab8f22dcef5a351074b01a3a91dc5e15d\noctober,NASICON_MD_F2_20261022.tar.gz,runs/F2_600K_seed20260811/md.traj,F2,600,20260811,33645405,31d2a3efc572039c280984a261d6866eebfb823e520aee7f4054f4b7db01447b\noctober,NASICON_MD_F2_20261022.tar.gz,runs/F2_600K_seed20260812/md.traj,F2,600,20260812,33645200,be98d85fef2a896c2b5863fe9e57005b323940a9a4c738331b88ff62647a75c1\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_pilot/ga_ord04_800K/md_800K.traj,F2,800,20260810,33644966,e48c1025b9a46d1d47ff9aedeb5a9c4f1440494c05d6dfe982e5d9ff611d0d53\noctober,NASICON_MD_F2_20261022.tar.gz,runs/F2_800K_seed20260811/md.traj,F2,800,20260811,33644852,375c52dd5d836b87dd900292be81a9f53e54139f80e3ad615852f1fad013f549\noctober,NASICON_MD_F2_20261022.tar.gz,runs/F2_800K_seed20260812/md.traj,F2,800,20260812,33644809,392f9e2d1c6a44dacf5f477fae8797f1f89212f08060dca44efd3bb0128307a8\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_93B191BDB2A419C1_ORD04_1000K/md.traj,F2,1000,20260810,33644793,0a9e415f5f4ac9382ecae134b37d1e79383d2a69941e44511fb3563dcb81f9d8\noctober,NASICON_MD_F2_20261022.tar.gz,runs/F2_1000K_seed20260811/md.traj,F2,1000,20260811,33644966,5422393087f687b399ec71373c43e517d7273aef799348a0991495484e196960\noctober,NASICON_MD_F2_20261022.tar.gz,runs/F2_1000K_seed20260812/md.traj,F2,1000,20260812,33644946,cbd5328c4eed63a65a91ae695dd0b516450c9fd2b848b574da91817fe2c0cd05\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_0D327B5C3BFCCC7A_ORD10_600K/md.traj,F3,600,20260810,33400778,33da850853af63c55aec5428c02b0dec278b213b6d281f910a632a49035e3c45\noctober,NASICON_MD_F3_20261022.tar.gz,runs/F3_600K_seed20260811/md.traj,F3,600,20260811,33401003,d3baf2cdf2cbb41a6ba5ca9b22895853d2b4261fb30592851cccf614b2d90db7\noctober,NASICON_MD_F3_20261022.tar.gz,runs/F3_600K_seed20260812/md.traj,F3,600,20260812,33401566,3515a2c19cc308b0944969d82ec3cd0a8433ebd9e12dea8e657a0c07224b120a\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_screen_800K/NASICON_C_0D327B5C3BFCCC7A_ORD10_800K/md.traj,F3,800,20260810,33400729,6926b1f29ba08e4b0d4e8d1947d743470c9eb172682186089599839aebb332f3\noctober,NASICON_MD_F3_20261022.tar.gz,runs/F3_800K_seed20260811/md.traj,F3,800,20260811,33401230,4d15b989611b190d8eaa2a103d57b3a2584c5a768320869c09e9089e8947f8a9\noctober,NASICON_MD_F3_20261022.tar.gz,runs/F3_800K_seed20260812/md.traj,F3,800,20260812,33400890,824308d649cf22553c8e051261ae19b69c7f6488d4b79afa42ad3af75e05096f\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_0D327B5C3BFCCC7A_ORD10_1000K/md.traj,F3,1000,20260810,33400770,5b20c6fddb5a154639c95596f358dfb0c01f61a6083c9bde20c7a4521a7ee8b6\noctober,NASICON_MD_F3_20261022.tar.gz,runs/F3_1000K_seed20260811/md.traj,F3,1000,20260811,33400203,8599d31c7fd728a69296424045937341e431682ff0511d40367d1a3d18716ecb\noctober,NASICON_MD_F3_20261022.tar.gz,runs/F3_1000K_seed20260812/md.traj,F3,1000,20260812,33400390,5bef13cbb4ed35337952393ea39095d1dbc7fe77785790025a42b6293f8d7cbd\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_C7DFF1D7F26CAF3D_ORD09_600K/md.traj,F4,600,20260810,33560387,8e83e66fda8402ec3330a824eb3e2e6cdacf3deb3debb854b38bc646a424127a\noctober,NASICON_MD_F4_20261022.tar.gz,runs/F4_600K_seed20260811/md.traj,F4,600,20260811,33560076,5e96afcfa4227f88b468261078c85f340686f1e395c1b14f2ad8b26674482920\noctober,NASICON_MD_F4_20261022.tar.gz,runs/F4_600K_seed20260812/md.traj,F4,600,20260812,33560159,ab68c8a2a72e18ed0eec6db871831d5b93c4b26410260f90f53d5ce7137ed093\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_screen_800K/NASICON_C_C7DFF1D7F26CAF3D_ORD09_800K/md.traj,F4,800,20260810,33560383,e93538775afd56e6cf96dd0e37a2e33a50bfa37e4947fd86862c1b92cd89d68d\noctober,NASICON_MD_F4_20261022.tar.gz,runs/F4_800K_seed20260811/md.traj,F4,800,20260811,33560440,15fac560bc7fcbe634056805e1f81e17c74c5477524d12931d84b44e2db502e4\noctober,NASICON_MD_F4_20261022.tar.gz,runs/F4_800K_seed20260812/md.traj,F4,800,20260812,33560288,d75e91a15b3efaf53a1c1be1bf687262db0e6c847fdc3d62f8e58672ac78c2df\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_C7DFF1D7F26CAF3D_ORD09_1000K/md.traj,F4,1000,20260810,33559986,34f78293b42bf6fd8e3de6ceb3a418a8fb97a738c0a896df7c0feb7ed94e65e2\noctober,NASICON_MD_F4_20261022.tar.gz,runs/F4_1000K_seed20260811/md.traj,F4,1000,20260811,33559701,624e1f35ea2186732e9647a030e5cbee7340506bcf0c946cc64544b1351c9f4f\noctober,NASICON_MD_F4_20261022.tar.gz,runs/F4_1000K_seed20260812/md.traj,F4,1000,20260812,33560330,3e800c7b8370311520b3d7ba1acb01e71357a5095f105ec01218b370081fa588\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_6AB9B2633213D5F3_ORD09_600K/md.traj,F5,600,20260810,33560613,5c2a9371c68e2c6eb74a755fa4c08268fd4f8879279ffe962f0c3b26da501413\noctober,NASICON_MD_F5_20261022.tar.gz,runs/F5_600K_seed20260811/md.traj,F5,600,20260811,33560522,492fbb738ac23dfc5d4c53470a7816aade64b71882bc8129d353946bf9eb0e3f\noctober,NASICON_MD_F5_20261022.tar.gz,runs/F5_600K_seed20260812/md.traj,F5,600,20260812,33560651,21b56e3ae8f32e97bf1317c9da7a5dabaf292c07e9e36c8e6a75c6eff6e823df\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_screen_800K/NASICON_C_6AB9B2633213D5F3_ORD09_800K/md.traj,F5,800,20260810,33560494,ee629e98fb3164a6116513a7efa3fdcb8833b9c2d58dfaabf2f8b27104012fb3\noctober,NASICON_MD_F5_20261022.tar.gz,runs/F5_800K_seed20260811/md.traj,F5,800,20260811,33560213,88bd170512cff869deae0780a707cd2eb7973be1d3d3acccb85265c9f79d9689\noctober,NASICON_MD_F5_20261022.tar.gz,runs/F5_800K_seed20260812/md.traj,F5,800,20260812,33560190,3cdf9fc3680b84a67d39b12ca6561616a9fa395224c0dd55a84de24a333214ef\naugust,nasicon-chgnet-raw-md-20260810.tar.gz,chgnet/md_finalists_multitemp/NASICON_C_6AB9B2633213D5F3_ORD09_1000K/md.traj,F5,1000,20260810,33560116,2371117e8c363baee67ce06d41a05a14a26084593232c8de4bea8693a99914bb\noctober,NASICON_MD_F5_20261022.tar.gz,runs/F5_1000K_seed20260811/md.traj,F5,1000,20260811,33560151,092f1179a7499605e8c095de14759214d53a905573019305ba9cebddd1bd65f1\noctober,NASICON_MD_F5_20261022.tar.gz,runs/F5_1000K_seed20260812/md.traj,F5,1000,20260812,33559796,37963fbc2779073a8e28ed8fc8cb865a76d037f7c513febfe5d53216441a212b\n'
FROZEN_D = {'F1|600|20260810': 8.938906733804532e-06, 'F1|600|20260811': 6.729988966735211e-06, 'F1|600|20260812': 4.527894619918665e-06, 'F1|800|20260810': 1.1203522453713272e-05, 'F1|800|20260811': 1.7275188775804304e-05, 'F1|800|20260812': 1.2307575646961994e-05, 'F1|1000|20260810': 1.9214525612886724e-05, 'F1|1000|20260811': 1.3920220228432052e-05, 'F1|1000|20260812': 2.2176083458597928e-05, 'F2|600|20260810': 3.204329263345552e-06, 'F2|600|20260811': 8.24248231516553e-06, 'F2|600|20260812': 7.702976941240897e-06, 'F2|800|20260810': 1.7372629398549052e-05, 'F2|800|20260811': 1.1099631223317917e-05, 'F2|800|20260812': 7.592862248656672e-06, 'F2|1000|20260810': 2.236407645569222e-05, 'F2|1000|20260811': 2.1677419305984827e-05, 'F2|1000|20260812': 2.041880538780865e-05, 'F3|600|20260810': 8.020831798483725e-06, 'F3|600|20260811': 1.1316773899599954e-05, 'F3|600|20260812': 7.266656091856436e-06, 'F3|800|20260810': 1.2396352831043102e-05, 'F3|800|20260811': 1.2229940830250191e-05, 'F3|800|20260812': 1.8154826010931115e-05, 'F3|1000|20260810': 1.7879728912849333e-05, 'F3|1000|20260811': 2.0536713888589744e-05, 'F3|1000|20260812': 1.1328454152371563e-05, 'F4|600|20260810': 5.204614744604581e-06, 'F4|600|20260811': 8.247378261646992e-06, 'F4|600|20260812': 7.072986088328694e-06, 'F4|800|20260810': 1.3088705729739237e-05, 'F4|800|20260811': 1.2239332966582828e-05, 'F4|800|20260812': 1.3045158814327926e-05, 'F4|1000|20260810': 2.3747981044008283e-05, 'F4|1000|20260811': 1.5623884824918358e-05, 'F4|1000|20260812': 1.8843151022230023e-05, 'F5|600|20260810': 5.524564222620367e-06, 'F5|600|20260811': 7.118974242265155e-06, 'F5|600|20260812': 6.460583638854206e-06, 'F5|800|20260810': 1.386201763140924e-05, 'F5|800|20260811': 8.904479727736188e-06, 'F5|800|20260812': 1.4826809978721932e-05, 'F5|1000|20260810': 1.5220797166650946e-05, 'F5|1000|20260811': 1.7403352033338484e-05, 'F5|1000|20260812': 1.238103089576129e-05}
FRAME_DT_PS = 0.02
N_FRAMES = 1251
PROD_START = 250
LAGS_PS = [4.0, 8.0, 12.0]
FIT_LAG_FRAMES = list(range(200, 701, 5))  # 4.0-14.0 ps, 0.1-ps step
OUT_DEFAULT = Path.home() / 'Desktop' / 'NASICON_45_TRANSPORT_INFLUENCE'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_ledger():
    rows = list(csv.DictReader(io.StringIO(LEDGER_CSV)))
    if len(rows) != 45:
        raise RuntimeError('Internal 45-file ledger is corrupted')
    for r in rows:
        r['member_bytes'] = int(r['member_bytes'])
        r['temperature_K'] = int(r['temperature_K'])
        r['key'] = (r['finalist'], r['temperature_K'], r['seed_label'])
    if len({r['key'] for r in rows}) != 45:
        raise RuntimeError('Ledger has duplicate run keys')
    return rows


def find_inputs(root, ledger, out):
    sizes = {r['member_bytes'] for r in ledger}
    raw_archives = {r['source_archive'] for r in ledger}
    direct, archives = [], []
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in {'.git','.venv','venv','node_modules','__pycache__'}
                   and (Path(base)/d).resolve() != out.resolve()]
        for name in files:
            p = Path(base)/name
            if name.endswith('.traj'):
                try:
                    if p.stat().st_size in sizes:
                        direct.append(p)
                except OSError:
                    pass
            elif name in raw_archives:
                archives.append(p)
    print(f'Candidates found: {len(direct)} extracted trajectories, {len(archives)} known raw archives.', flush=True)
    return direct, archives


def derive_positions(path):
    tr = Trajectory(str(path), mode='r')
    try:
        if len(tr) != N_FRAMES:
            raise ValueError('Expected 1251 frames, got ' + str(len(tr)))
        frames = [tr[i] for i in range(N_FRAMES)]
    finally:
        tr.close()
    cell = np.asarray(frames[0].cell.array, dtype=float)
    if not np.all(np.isfinite(cell)) or abs(np.linalg.det(cell)) < 1e-10:
        raise ValueError('Invalid cell')
    if not np.all([bool(np.all(f.pbc)) for f in (frames[0],frames[250],frames[-1])]):
        raise ValueError('Periodic boundary expected on all axes')
    if max(np.max(np.abs(np.asarray(f.cell.array)-cell)) for f in (frames[250],frames[-1])) > 1e-5:
        raise ValueError('Cell changed; NVT fixed-cell protocol invalid')
    symbols = np.asarray(frames[0].get_chemical_symbols())
    if not np.array_equal(symbols,np.asarray(frames[-1].get_chemical_symbols())):
        raise ValueError('Atom identities changed')
    na = np.flatnonzero(symbols == 'Na')
    fw = np.flatnonzero(symbols != 'Na')
    if len(na) < 20 or len(fw) < 100:
        raise ValueError('Unexpected Na/framework counts')
    positions = np.stack([np.asarray(f.positions, dtype=float) for f in frames])
    inv = np.linalg.inv(cell)
    frac = positions @ inv
    delta = np.diff(frac,axis=0)
    delta -= np.round(delta)
    # Identical nearest-image fractional unwrap and non-Na mass-weighted drift control
    unwrap = np.empty_like(frac)
    unwrap[0] = frac[0]
    unwrap[1:] = frac[0] + np.cumsum(delta,axis=0)
    unwrap = unwrap @ cell
    mass = np.asarray(frames[0].get_masses(),dtype=float)[fw]
    mass /= mass.sum()
    fw_com = np.einsum('tij,i->tj',unwrap[:,fw,:],mass)
    unwrap -= (fw_com-fw_com[0])[:,None,:]
    prod = unwrap[PROD_START:,na,:]
    return prod, len(na)


def slope_d(t,y):
    return float(np.polyfit(np.asarray(t,dtype=float),np.asarray(y,dtype=float),1)[0]/6.0*1e-4)


def audit_one(path,row):
    prod,n_na=derive_positions(path)
    msd_by_lag = {}
    for lagf in FIT_LAG_FRAMES:
        diff=prod[lagf:]-prod[:-lagf]
        sq=np.einsum('tij,tij->ti',diff,diff)
        msd_by_lag[lagf]=np.mean(sq,axis=0)
    y=np.stack([msd_by_lag[l] for l in FIT_LAG_FRAMES])
    times=np.array(FIT_LAG_FRAMES,dtype=float)*FRAME_DT_PS
    full_d=slope_d(times,np.mean(y,axis=1))
    expected=FROZEN_D[f"{row['finalist']}|{row['temperature_K']}|{row['seed_label']}"]
    rel_err=abs(full_d-expected)/max(abs(expected),1e-20)
    passed=(rel_err<=1e-5)
    # Use the 8-ps per-ion MSD as a single predefined activity ranking.
    proxy=msd_by_lag[400]
    ranks=np.argsort(-proxy,kind='stable')
    k=max(1,int(math.ceil(n_na*0.10)))
    good_one=np.ones(n_na,dtype=bool)
    good_one[ranks[0]]=False
    good_ten=np.ones(n_na,dtype=bool)
    good_ten[ranks[:k]]=False
    d_drop_one=slope_d(times,np.mean(y[:,good_one],axis=1))
    d_drop_ten=slope_d(times,np.mean(y[:,good_ten],axis=1))
    out=dict(candidate=row['finalist'],temperature_K=row['temperature_K'],seed=row['seed_label'],
             n_na=n_na,top10_count=k,run_sha256=row['sha256'],
             D_replayed_cm2_s=full_d,D_frozen_cm2_s=expected,
             D_relative_error=rel_err,D_baseline_pass=passed,
             D_without_top_one_cm2_s=d_drop_one,
             D_without_top10pct_cm2_s=d_drop_ten,
             D_delta_remove_one_fraction=(full_d-d_drop_one)/full_d if full_d>0 else float('nan'),
             D_delta_remove_top10pct_fraction=(full_d-d_drop_ten)/full_d if full_d>0 else float('nan'))
    for ps in LAGS_PS:
        lagf=int(round(ps/FRAME_DT_PS))
        v=msd_by_lag[lagf]
        tot=float(np.sum(v))
        sv=np.sort(v)[::-1]
        out[f'msd_{int(ps)}ps_top1_fraction']=float(sv[0]/tot)
        out[f'msd_{int(ps)}ps_top10pct_fraction']=float(np.sum(sv[:k])/tot)
        out[f'msd_{int(ps)}ps_effective_ion_fraction']=float((tot**2/np.sum(v*v))/n_na)
    delta=prod[400:]-prod[:-400]
    r=np.sqrt(np.einsum('tij,tij->ti',delta,delta))
    out['p8A_8ps_all_events']=float(np.mean(r>8))
    out['n_na_with_gt8A_events']=int(np.sum(np.any(r>8,axis=0)))
    return out


def csv_write(path, rows):
    if not rows:
        path.write_text('No verified runs\n')
        return
    with open(path,'w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows,errors,missing):
    lines=['NASICON: SPARSE Na MOTION AND TRACER-D SENSITIVITY AUDIT',
           'Read-only postprocessing of the frozen 45 trajectory ledger.',
           'Primary: per-Na MSD at 8 ps; 4 and 12 ps are sensitivity lags.',
           'Influence: full time-origin MSD 4-14 ps versus same-run removal of high-8-ps-MSD ions.',
           'No new MD / DFT / ML training; no claim of prospective prediction.', '']
    passed=sum(bool(r['D_baseline_pass']) for r in rows)
    lines.append(f'SHA-verified runs: {len(rows)}/45 | stored-D reproduced: {passed}/{len(rows)}')
    if errors:
        lines.append('ERRORS: '+ '; '.join(errors[:12]))
    if missing:
        lines.append('MISSING: '+', '.join(missing))
    if len(rows)!=45 or passed!=45:
        lines += ['','STOP: incomplete or nonreproducing source data; no scientific conclusion should be drawn.']
        return lines, []
    summary=[]
    lines+=['','F1-F5 x 600/800/1000 K: three-seed descriptive summary:',
            'candidate temp  top10_MSD_share(med,range)  top1_MSD_share(med)  D_change_remove_top1(med)  D_change_remove_top10(med)']
    for cand in ('F1','F2','F3','F4','F5'):
        for temp in (600,800,1000):
            grp=sorted([r for r in rows if r['candidate']==cand and r['temperature_K']==temp],key=lambda r:r['seed'])
            if len(grp)!=3:
                raise ValueError('Missing condition '+cand+str(temp))
            def arr(key): return np.array([r[key] for r in grp],dtype=float)
            share=arr('msd_8ps_top10pct_fraction')
            sh1=arr('msd_8ps_top1_fraction')
            d1=arr('D_delta_remove_one_fraction')
            dk=arr('D_delta_remove_top10pct_fraction')
            summary.append(dict(candidate=cand,temperature_K=temp,n_seeds=3,
                median_top10_MSD_share=float(np.median(share)),
                min_top10_MSD_share=float(share.min()),max_top10_MSD_share=float(share.max()),
                median_top1_MSD_share=float(np.median(sh1)),
                median_D_fraction_change_remove_one=float(np.median(d1)),
                median_D_fraction_change_remove_top10=float(np.median(dk)),
                mean_original_D_cm2_s=float(np.mean(arr('D_replayed_cm2_s'))),
                mean_without_top1_cm2_s=float(np.mean(arr('D_without_top_one_cm2_s'))),
                mean_without_top10cm2_s=float(np.mean(arr('D_without_top10pct_cm2_s')))))
            lines.append(f"{cand:<3} {temp:<4}  {np.median(share):.3f} [{share.min():.3f},{share.max():.3f}]"
                         f"             {np.median(sh1):.3f}                    {np.median(d1):+.1%}"
                         f"                        {np.median(dk):+.1%}")
    lines += ['', '800 K rank sensitivity using THREE-SEED MEANS (descriptive):']
    at800=[s for s in summary if s['temperature_K']==800]
    for col,title in [('mean_original_D_cm2_s','full D'),('mean_without_top1_cm2_s','remove one highest 8-ps-MSD Na per run'),
                      ('mean_without_top10cm2_s','remove top 10% per run')]:
        order=sorted(at800,key=lambda s:s[col],reverse=True)
        lines.append(title+': '+ ' > '.join(f"{s['candidate']}({s[col]:.3e})" for s in order))
    lines += ['', 'INTERPRETATION BOUNDARIES:',
              '- Per-Na mobility and rare events reuse correlated time origins.',
              '- A high top-10 share indicates sampled heterogeneity, not an equilibrium mobile-ion fraction.',
              '- Exclusion of top movers is a POST-SELECTION diagnostic, not a new physical diffusivity.',
              '- Clipped/negative leave-out slopes may reflect short-run noise.',
              '- Three velocity seeds share one occupational configuration per finalist.',
              '- F1-F5 are distinct formulas with different Na and dopant contents.',
              '- An 800 K rank reversal is a robustness warning, not evidence for a better room-T conductor.',
              '- Only consider manuscript updates once all 45 archived full-D baselines reproduce.']
    return lines,summary


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path.home()/'Projects'/'Mahdi')
    ap.add_argument('--out',type=Path,default=OUT_DEFAULT)
    args=ap.parse_args()
    root=args.root.expanduser().resolve()
    out=args.out.expanduser().resolve()
    if not root.is_dir():
        ap.error('Input folder does not exist: '+str(root))
    out.mkdir(parents=True,exist_ok=True)
    ledger=read_ledger()
    by_hash={(r['member_bytes'],r['sha256']):r for r in ledger}
    available={}
    errors=[]
    direct, archives=find_inputs(root,ledger,out)
    for p in direct:
        try:
            size=p.stat().st_size
            digest=sha(p)
            r=by_hash.get((size,digest))
            if r and r['key'] not in available:
                available[r['key']]=('direct',p,r)
                print('Verified extracted',*r['key'],flush=True)
        except Exception as e:
            errors.append('file '+str(p)+': '+str(e))
    data=[]
    processed=set()
    for key,(_,p,r) in sorted(available.items()):
        print('Analyzing extracted',*key,flush=True)
        try:
            data.append(audit_one(p,r))
            processed.add(key)
        except Exception as e:
            errors.append(str(key)+': '+str(e))
            print('ERROR:',str(key),str(e),flush=True)
    target_archives=defaultdict(dict)
    for r in ledger:
        if r['key'] not in processed:
            target_archives[r['source_archive']][r['member_path'].lstrip('./')]=r
    # Read each archive only once as a stream. Exact member-size-SHA required.
    for archive in sorted(archives, key=lambda p: p.name):
        needed=target_archives.get(archive.name)
        if not needed:
            continue
        print('Scanning archive:',archive.name,flush=True)
        try:
            with tarfile.open(archive,mode='r|gz') as tf:
                for member in tf:
                    name=member.name.lstrip('./')
                    r=needed.get(name)
                    if r is None or r['key'] in processed or not member.isfile():
                        continue
                    if member.size != r['member_bytes']:
                        errors.append('Wrong archived member size '+name)
                        continue
                    src=tf.extractfile(member)
                    if src is None:
                        errors.append('Cannot read '+name)
                        continue
                    with tempfile.NamedTemporaryFile(suffix='.traj',dir=out,delete=False) as tmp:
                        tmp_path=Path(tmp.name)
                        h=hashlib.sha256()
                        for chunk in iter(lambda:src.read(1024*1024),b''):
                            h.update(chunk)
                            tmp.write(chunk)
                    try:
                        if h.hexdigest()!=r['sha256']:
                            raise ValueError('SHA mismatch: '+name)
                        print('Verified archived / analyzing',*r['key'],flush=True)
                        data.append(audit_one(tmp_path,r))
                        processed.add(r['key'])
                    except Exception as e:
                        errors.append(str(r['key'])+': '+str(e))
                        print('ERROR:',str(r['key']),str(e),flush=True)
                    finally:
                        tmp_path.unlink(missing_ok=True)
        except Exception as e:
            errors.append(str(archive)+': '+str(e))
    missing=['/'.join(map(str,r['key'])) for r in ledger if r['key'] not in processed]
    data.sort(key=lambda r:(r['candidate'],r['temperature_K'],r['seed']))
    lines,summary=summarize(data,errors,missing)
    csv_write(out/'per_run_45.csv',data)
    csv_write(out/'per_condition_15.csv',summary)
    (out/'NASICON_45_LOCAL_EXPERT_SUMMARY.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)
    print('\nSmall report:',out/'NASICON_45_LOCAL_EXPERT_SUMMARY.txt')
    if len(data)!=45 or not all(x['D_baseline_pass'] for x in data):
        sys.exit(3)

if __name__=='__main__':
    main()
