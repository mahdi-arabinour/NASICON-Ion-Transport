#!/usr/bin/env python3
"""Validate selected QE source files and prepare runnable inputs (no QE computation).

Accepted source calculations are F1, F2, F3 and F5. F4 is a retained
nonconverged final common-BFGS attempt, not an accepted geometry.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

DFT = Path(__file__).resolve().parent
SOURCE = DFT / 'qe_evidence'
PSEUDOS = DFT / 'frozen_inputs' / 'pseudopotentials'
INPUTS = {
    'F1': 'F1/vc_relax_converged.in',
    'F2': 'F2/final/F2_final_common_vc_relax_CORRECT.in',
    'F3': 'F3/vc_relax_converged.in',
    'F4': 'F4/rescue/common_bfgs/F4_final_common_bfgs_from_fire4.in',
    'F5': 'F5/vc_relax_converged.in',
}
ACCEPTED = {'F1', 'F2', 'F3', 'F5'}

def load_and_validate(finalist, verify_pseudos=False):
    source = SOURCE / INPUTS[finalist]
    data = source.read_text(encoding='utf-8')
    metadata = json.loads((PSEUDOS / 'SSSP_1.3.0_PBE_efficiency.json').read_text())
    species = re.search(
        r'(?ims)^ATOMIC_SPECIES\s*\n(.*?)(?=^\s*(?:ATOMIC_POSITIONS|K_POINTS|CELL_PARAMETERS|OCCUPATIONS|CONSTRAINTS)\b|\Z)',
        data)
    if not species:
        raise ValueError(f'{finalist}: Missing ATOMIC_SPECIES')
    for line in species.group(1).splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f'{finalist}: Invalid species line {line}')
        element, _, pp_filename = fields
        record = metadata.get(element) or metadata.get(element.lower())
        if not record or record.get('filename') != pp_filename:
            raise ValueError(f'{finalist}: Pseudopotential identity mismatch for {element}')
        if verify_pseudos:
            pseudo = PSEUDOS / pp_filename
            if not pseudo.is_file():
                raise FileNotFoundError(f'{finalist}: Missing licensed source UPF: {pp_filename}')
            if hashlib.md5(pseudo.read_bytes()).hexdigest().lower() != record['md5'].lower():
                raise ValueError(f'{finalist}: Pseudopotential checksum mismatch')
    for prop in ('outdir', 'pseudo_dir'):
        if not re.search(r'(?im)^\s*' + prop + r'\s*=\s*[\"\'][^\"\']+[\"\']', data):
            raise ValueError(f'{finalist}: Missing {prop}')
    if not re.search(r"(?im)^\s*calculation\s*=\s*['\"]vc-relax['\"]",data):
        raise ValueError(f'{finalist}: Expected vc-relax calculation')
    return data

def to_portable(source_text, finalist):
    text = source_text
    for parameter, value in (
        ('outdir','./qe_tmp'),
        ('pseudo_dir','../../frozen_inputs/pseudopotentials'),
    ):
        regex = re.compile(r"(?im)^(\s*" + parameter + r"\s*=\s*)['\"][^'\"\r\n]+['\"]")
        text, count = regex.subn(lambda match: match.group(1) + "'" + value + "'", text, count=1)
        if count != 1:
            raise ValueError(f'{finalist}: Missing or duplicate {parameter}')
    return text

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('validate','prepare','verify-pseudos'))
    parser.add_argument('finalist', nargs='?', choices=tuple(INPUTS))
    args = parser.parse_args()
    selected = (args.finalist,) if args.finalist else tuple(INPUTS)
    for finalist in selected:
        data = load_and_validate(finalist, args.action == 'verify-pseudos')
        print(f'{finalist}: {"ACCEPTED" if finalist in ACCEPTED else "NOT_CONVERGED"} source input validated')
        if args.action == 'prepare':
            target = DFT / 'portable_runs' / finalist
            if target.exists():
                raise FileExistsError(f'Refusing to overwrite: {target}')
            target.mkdir(parents=True)
            (target / 'qe_tmp').mkdir()
            output = target / f'{finalist}_vc_relax.in'
            output.write_text(to_portable(data, finalist), encoding='utf-8')
            print(f'Prepared: {output.relative_to(DFT)}')
    print('No Quantum ESPRESSO computation executed')

if __name__ == '__main__':
    main()
