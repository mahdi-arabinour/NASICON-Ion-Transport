#!/usr/bin/env python3
"""Check retained original QE evidence. No QE runs, imports, or network access."""

from pathlib import Path
import csv
import hashlib
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'dft' / 'qe_evidence'
RY_TO_EV = 13.605693122994
EXPECTED = {'F1': 'CONVERGED', 'F2': 'CONVERGED', 'F3': 'CONVERGED',
            'F4': 'NOT_CONVERGED', 'F5': 'CONVERGED'}
OUTPUTS = {
    'F1': 'F1/vc_relax_converged.out',
    'F2': 'F2/final/F2_final_common_vc_relax_CORRECT.out',
    'F3': 'F3/vc_relax_converged.out',
    'F5': 'F5/vc_relax_converged.out',
}

checks = 0

def require(value, message):
    global checks
    checks += 1
    if not value:
        raise AssertionError(message)


def file_text(rel):
    p = EVIDENCE / rel
    require(p.is_file(), 'Missing evidence: ' + rel)
    return p.read_text(encoding='utf-8', errors='replace')


def hash_file(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def last_energy(text):
    vals = re.findall(r'^!\s+total energy\s*=\s*(-?\d+\.\d+)\s+Ry', text, re.M)
    require(bool(vals), 'Cannot find final total QE energy')
    return float(vals[-1])


def main():
    manifest = EVIDENCE / 'FILE_PROVENANCE.tsv'
    with manifest.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    require(len(rows) == 24, 'Expected 24 retained QE evidence files')
    paths = [r['relative_path'] for r in rows]
    require(len(set(paths)) == len(paths), 'Duplicated evidence path')
    for row in rows:
        p = EVIDENCE / row['relative_path']
        require(p.is_file(), 'Missing '+row['relative_path'])
        require(hash_file(p) == row['sha256'], 'Source hash mismatch: '+row['relative_path'])

    status_text = file_text('STATUS.tsv')
    status = {r['candidate']: r for r in csv.DictReader(status_text.splitlines(), delimiter='\t')}
    require(set(status) == set(EXPECTED), 'Unexpected candidate list in original status')
    published_status_path = ROOT / 'dft/qe_evidence/finalist_dft_status.csv'
    published_status = {r['dft_finalist']: r for r in csv.DictReader(published_status_path.open())}
    require(set(published_status) == set(EXPECTED), 'Unexpected candidate list in released DFT status')

    for final, expected in EXPECTED.items():
        require(status[final]['dft_status'] == expected, final+' original status conflict')
        require(published_status[final]['dft_status'] == expected, final+' release status conflict')
        expected_available = expected == 'CONVERGED'
        require((status[final]['converged_geometry_available'] == 'YES') == expected_available,
                final+' original accepted-geometry flag conflict')
        cif = published_status[final]['accepted_dft_structure']
        require((bool(cif) and (ROOT/cif).is_file()) if expected_available else not cif,
                final+' accepted structure missing or incorrectly assigned')

    for final, name in OUTPUTS.items():
        t = file_text(name)
        for token in ('bfgs converged in', 'End of BFGS Geometry Optimization', 'JOB DONE.'):
            require(token in t, final+': cannot confirm '+token)
        print(final, 'CONVERGED', 'QE_BFGS_AND_JOB_DONE=PASS')

    f4_reports = [
        'F4/rescue/FIRE4/F4_fire_precondition_4steps.out',
        'F4/rescue/common_bfgs/F4_final_common_bfgs_from_fire4.out',
    ]
    for name in f4_reports:
        t = file_text(name)
        require('bfgs converged in' not in t, 'Incorrect F4 geometry convergence: '+name)
        require('End of BFGS Geometry Optimization' not in t,
                'Unexpected geometry-convergence marker for '+name)
    f4_status = file_text('F4/F4_FINAL_STATUS_20260814.txt')
    require('final_F4_DFT_validation_status=NOT_CONVERGED' in f4_status,
            'F4 original status record does not confirm nonconvergence')
    print('F4 NOT_CONVERGED', 'RETAINED_FIRE_AND_FINAL_BFGS=CHECKED')

    gamma = file_text('F3_kpoint/gamma/F3_gamma.scf.out')
    k222 = file_text('F3_kpoint/k222/F3_k222_backend.scf.out')
    require('convergence has been achieved' in gamma, 'F3 gamma SCF did not converge')
    require('convergence has been achieved' in k222, 'F3 2x2x2 SCF did not converge')
    require('JOB DONE.' in gamma, 'F3 gamma did not terminate cleanly')
    require('JOB DONE.' not in k222, 'Unexpected F3 2x2x2 clean termination')
    require('No space left on device' in k222,
            'Missing recorded F3 2x2x2 storage failure')
    E0, E1 = last_energy(gamma), last_energy(k222)
    nat = int(status['F3']['nat'])
    delta_mev_atom = abs(E1-E0)*RY_TO_EV*1000/nat
    require(abs(delta_mev_atom-0.01106351) < 0.00001,
            'F3 independent energy comparison differs from original record')
    require(delta_mev_atom < 1, 'F3 sensitivity threshold exceeded')
    print(f'F3_KPOINT GAMMA={E0:.8f}Ry K222={E1:.8f}Ry DELTA={delta_mev_atom:.8f}meV_per_atom')
    print('F3_K222_TERMINATION=NOT_CLEAN_AFTER_ELECTRONIC_CONVERGENCE')
    print(f'QE_EVIDENCE_VERIFICATION=PASS, files={len(rows)}, checks={checks}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, AssertionError) as ex:
        print('QE_EVIDENCE_VERIFICATION=FAIL:',ex,file=sys.stderr)
        sys.exit(1)
