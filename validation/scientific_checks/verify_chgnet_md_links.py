#!/usr/bin/env python3
"""Read-only check of saved NASICON structure, CHGNet, and MD input/output links.

This does not run structure generation, train a model, load CHGNet, or decode ASE.
"""
from pathlib import Path
import csv, hashlib, json, sys

ROOT=Path(__file__).resolve().parents[2]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def rows(rel):
    with (ROOT/rel).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def cif_path(raw):
    p=ROOT/raw
    if not p.is_file() and raw.startswith('structures/chgnet_relaxed/cif/'):
        p=ROOT/'structures/explicit_100/chgnet_relaxed/cif'/Path(raw).name
    return p

def main():
    errs=[]; cnt={}
    reg=rows('structures/explicit_100/structure_registry.csv')
    relax=rows('chgnet/static/results/relaxation_summary.csv')
    records=list((ROOT/'chgnet/static/results/records').glob('*.json'))
    cnt['structure_registry']=len(reg)
    cnt['relaxation_summary']=len(relax)
    cnt['relaxation_records']=len(records)
    if (len(reg),len(relax),len(records))!=(100,100,100):errs.append('100-structure count mismatch')
    regids={r['structure_id'] for r in reg}
    byid={r['structure_id']:r for r in relax}
    if regids!=set(byid):errs.append('structure/relaxation ID mismatch')
    recordmap={}
    for path in records:
        data=json.loads(path.read_text())
        if data['structure_id'] in recordmap: errs.append('duplicate run record')
        recordmap[data['structure_id']]=data
    if set(recordmap)!=regids:errs.append('JSON/registry ID mismatch')
    for r in reg:
        sid=r['structure_id']; inp=ROOT/r['input_cif']
        if not inp.is_file():errs.append('missing input '+sid);continue
        record=recordmap.get(sid,{})
        if sha(inp)!=record.get('input_sha256'):errs.append('input checksum drift '+sid)
        rr=byid.get(sid,{})
        if rr.get('relax_status')!=record.get('relax_status'):errs.append('status drift '+sid)
        out=cif_path(rr.get('relaxed_cif','')) if rr.get('relaxed_cif') else None
        if out is None or not out.is_file():errs.append('missing relaxed CIF '+sid)
        if rr.get('relaxed_cif','').startswith('structures/chgnet_relaxed/'):
            errs.append('uncorrected published relaxed-CIF path '+sid)
    finalist=rows('structures/finalists_5/FINALISTS.csv')
    if len(finalist)!=5:errs.append('not five finalists')
    # Stored raw trajectory source verification is independent of MD postprocessing.
    m=rows('raw_md/provenance/VERIFIED_TRAJECTORY_SHA256.csv')
    cnt['raw_md_trajectories']=len(m)
    keys=set()
    for r in m:
        key=(r['finalist'],int(r['temperature_K']),int(r['seed_label']))
        if key in keys:errs.append('duplicate raw MD condition '+str(key))
        keys.add(key)
        p=ROOT/'raw_md'/r['dataset_member']
        if not p.is_file(): errs.append('missing raw MD '+str(key));continue
        if int(r['bytes'])!=p.stat().st_size or sha(p)!=r['sha256']:
            errs.append('raw MD checksum mismatch '+str(key))
    expected={(f'F{i}',t,seed) for i in range(1,6)
              for t in (600,800,1000) for seed in (20260810,20260811,20260812)}
    if len(m)!=45 or keys!=expected:errs.append('incomplete raw MD grid')
    # Archived first-seed campaign: nine additional screened cases plus one Ga pilot.
    screen=list((ROOT/'chgnet/md_800K/runs/campaign').glob('NASICON_C_*/metadata.json'))
    pilot=list((ROOT/'chgnet/md_800K/runs/pilot').glob('*/md_metadata.json'))
    cnt['screened_800K_metadata']=len(screen)+len(pilot)
    if len(screen)!=9 or len(pilot)!=1:errs.append('ten-candidate 800K run metadata incomplete')
    multi=list((ROOT/'chgnet/md_multitemp/runs').glob('NASICON_C_*/metadata.json'))
    cnt['additional_multitemp_metadata']=len(multi)
    if len(multi)!=10:errs.append('10 additional 600/1000K original-seed records incomplete')
    # Validate the recorded MD starting configurations against the retained
    # exact CHGNet-relaxed CIFs; original location labels may be stale, but
    # source bytes are identified by their original SHA-256 hashes.
    input_metadata=screen+pilot+multi
    cnt['md_starting_cif_sha_checks']=len(input_metadata)
    for metadata_file in input_metadata:
        item=json.loads(metadata_file.read_text())
        sid=item['structure_id']
        source=ROOT/'structures/explicit_100/chgnet_relaxed/cif'/(sid+'_relaxed.cif')
        if not source.is_file():
            errs.append('missing MD starting geometry '+sid)
        elif sha(source)!=item.get('input_sha256'):
            errs.append('MD starting geometry checksum drift '+sid)
    for key,val in sorted(cnt.items()):print(f'{key}={val}')
    if errs:
        for s in errs[:30]:print('FAIL',s,file=sys.stderr)
        print('FAILED with',len(errs),'issues',file=sys.stderr)
        return 1
    print('PASS: source structure/CHGNet/MD chain and raw-byte checks; no simulations run')
    return 0
if __name__=='__main__':raise SystemExit(main())
