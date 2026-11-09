#!/usr/bin/env python3
"""Read-only check of August/October CHGNet raw-trajectory manifests.

By default validates manifests and historical hashes only. Does not read large
external archives unless --check-archives is set. Does not run simulations.
"""

import argparse
import csv
import hashlib
import pathlib
import re
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
VALID_SHA = re.compile(r"^[a-f0-9]{64}$")


def read_tsv(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def hash_stream(fileobj):
    h = hashlib.sha256()
    while True:
        chunk = fileobj.read(1024 * 1024)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives-root', type=pathlib.Path,
                        help='Base for local paths recorded relative to Projects/Mahdi')
    parser.add_argument('--check-archives', action='store_true',
                        help='Read and SHA-check all six compressed external archives')
    parser.add_argument('--check-members', action='store_true',
                        help='Also stream and SHA-check every archived trajectory member')
    args = parser.parse_args()

    require(not (args.check_members and not args.check_archives),
            '--check-members requires --check-archives')
    require(not (args.check_archives and args.archives_root is None),
            '--check-archives requires --archives-root')

    arch = read_tsv('ARCHIVE_SHA256.tsv')
    aug = read_tsv('AUGUST_TRAJECTORIES_SHA256.tsv')
    octo = read_tsv('OCTOBER_TRAJECTORIES_SHA256.tsv')
    original = read_csv(ROOT/'chgnet/md_multitemp/provenance/INPUT_SHA256SUMS.csv')

    require(len(arch) == 6, 'Expected six distinct archive records')
    require(len(aug) == 21, 'Expected 21 August trajectory records')
    require(len(octo) == 30, 'Expected 30 October trajectory records')
    require(len(original) == 15, 'Expected 15 original August finalist inputs')
    manifest_archives = {r['location_relative_to_Projects_Mahdi'].split('/')[-1] for r in arch}
    expected_archives = {'nasicon-chgnet-raw-md-20260810.tar.gz'} | {
        f'NASICON_MD_F{f}_20261022.tar.gz' for f in range(1,6)
    }
    require(manifest_archives == expected_archives, 'Archive list differs from six expected names')
    for r in arch:
        require(VALID_SHA.fullmatch(r['archive_sha256']) is not None, 'Invalid archive SHA-256')
        require(int(r['compressed_bytes']) > 0, 'Nonpositive compressed archive size')
        path = pathlib.PurePosixPath(r['location_relative_to_Projects_Mahdi'])
        require(not path.is_absolute() and '..' not in path.parts, 'Unsafe local archive path')
    require(len({r['location_relative_to_Projects_Mahdi'] for r in arch}) == 6,
            'Duplicate archive locations')
    orig_hashes = {r['trajectory']: r['trajectory_sha256'] for r in original}
    aug_orig = {r['member_path']: r['member_sha256'] for r in aug
                if r['role'] == 'original_finalist'}
    require(len(aug_orig) == 15, 'Expected 15 original finalist paths in August manifest')
    require(aug_orig == orig_hashes, 'Historical original finalist hashes differ from August 11')
    require(sum(r['historical_hash_verification'] == 'PASS' for r in aug) == 15,
            'Expected 15 PASS marks in historical-hash column')
    require(all(r['archive'] == 'nasicon-chgnet-raw-md-20260810.tar.gz' for r in aug),
            'Unexpected August archive identity')
    require(any(r['member_path'] == 'chgnet/md_pilot/ga_ord04_800K/md_800K.traj'
                and r['finalist'] == 'F2' and r['role'] == 'original_finalist'
                for r in aug), 'F2 original 800K pilot member missing')
    require(len({r['member_path'] for r in aug}) == 21, 'Duplicate August members')
    require(all(VALID_SHA.fullmatch(r['member_sha256']) is not None for r in aug),
            'Bad August member SHA-256')
    expected_grid = {(f'F{f}', str(t), str(s))
                     for f in range(1,6) for t in (600,800,1000)
                     for s in (20260811,20260812)}
    actual_grid = {(r['finalist'], r['temperature_K'], r['seed_label']) for r in octo}
    require(actual_grid == expected_grid, 'October finalist/temperature/seed grid incomplete')
    require(len({(r['archive'], r['member_path']) for r in octo}) == 30,
            'Duplicate October archive members')
    require(all(VALID_SHA.fullmatch(r['member_sha256']) is not None for r in octo),
            'Bad October member SHA-256')
    for r in octo:
        require(r['archive'] == f"NASICON_MD_{r['finalist']}_20261022.tar.gz",
                'October finalist/archive mismatch')
        expect = f"runs/{r['finalist']}_{r['temperature_K']}K_seed{r['seed_label']}/md.traj"
        require(r['member_path'] == expect, 'October member path is not canonical')
    print('PASS: 6 archive hashes, 21 August member hashes, 15 original historical matches,')
    print('      and 30 October members in the complete 5 x 3 x 2 grid.')

    if args.check_archives:
        allrows = aug+octo
        for rec in arch:
            path=args.archives_root/rec['location_relative_to_Projects_Mahdi']
            require(path.is_file(), f'Archive is missing: {path}')
            require(path.stat().st_size == int(rec['compressed_bytes']),
                    f'Archive size mismatch: {path}')
            with path.open('rb') as f:
                require(hash_stream(f) == rec['archive_sha256'],
                        f'Compressed archive SHA-256 mismatch: {path}')
            print(f'PASS: compressed archive: {path.name}')
            if args.check_members:
                wanted={r['member_path']:r['member_sha256'] for r in allrows
                        if r['archive'] == path.name}
                found=set()
                with tarfile.open(path,'r:gz') as tar:
                    for m in tar:
                        if not m.isfile() or m.name not in wanted:
                            continue
                        require(m.name not in found, f'Duplicate member: {m.name}')
                        stream=tar.extractfile(m)
                        require(stream is not None, f'Cannot read member: {m.name}')
                        with stream:
                            require(hash_stream(stream) == wanted[m.name],
                                    f'Member SHA-256 mismatch: {m.name}')
                        found.add(m.name)
                require(found == set(wanted), f'Archive member set incomplete: {path.name}')
                print(f'PASS: {len(found)} original .traj member hashes: {path.name}')
    else:
        print('External raw archive bytes were not accessed (manifests only).')
    print('No scientific calculations or source-file modifications.')


if __name__ == '__main__':
    main()
