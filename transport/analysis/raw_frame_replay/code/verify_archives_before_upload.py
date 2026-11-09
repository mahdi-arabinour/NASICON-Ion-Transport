#!/usr/bin/env python3
"""Read-only Mac check of six locally recovered original archives before deposit."""
import argparse,csv,hashlib,sys
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,help='Parent directory of the six separately retained source archive containers')
    a=p.parse_args()
    manifest=Path(__file__).resolve().parents[4]/'transport/raw_trajectory_manifest/frozen_provenance/ARCHIVE_SHA256.tsv'
    rows=list(csv.DictReader(manifest.open(newline=''),delimiter='\t'))
    if len(rows)!=6: raise SystemExit('FAIL: Expected six archive rows')
    errors=[]
    for r in rows:
        f=Path(a.root)/r['location_relative_to_Projects_Mahdi']
        if not f.is_file():
            print('MISSING',f);errors.append(str(f));continue
        size=f.stat().st_size
        actual=sha(f)
        ok=(size==int(r['compressed_bytes']) and actual==r['archive_sha256'])
        print(('PASS' if ok else 'FAIL'),f.name,'bytes=',size,'sha256=',actual)
        if not ok:errors.append(str(f))
    result=Path(__file__).with_name('NASICON_45_RAW_TRAJ_RESULTS_VERIFIED.zip')
    if result.is_file():
        got=sha(result)
        check=got=='bfd67d8d13aa9ee34443f253d0f1fa98d1d478cef5bcf3b51df59a5773ece386'
        print(('PASS' if check else 'FAIL'),'verified replay output ZIP',got)
        if not check:errors.append(str(result))
    if errors:print('FAIL:',len(errors),'files wrong or missing');return 1
    print('PASS: all six original archive SHA-256 digests and lengths match the frozen source manifest')
    print('No archives were extracted, changed, or simulated.')
    return 0
if __name__=='__main__': sys.exit(main())
