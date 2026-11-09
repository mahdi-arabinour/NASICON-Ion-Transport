"""Diffraction source paths resolve inside the research release."""

from pathlib import Path
import csv
import hashlib

ROOT = Path(__file__).resolve().parents[2]


def test_source_cifs_use_portable_paths_and_matching_hashes():
    path = ROOT / 'validation/structural_strengthening/corrected_S22/FigureS22_authoritative_summary.csv'
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert {row['finalist'] for row in rows} == {'F1', 'F2', 'F3', 'F5'}
    for row in rows:
        rel = Path(row['source_cif'])
        assert not rel.is_absolute()
        assert '..' not in rel.parts
        source = ROOT / rel
        assert source.is_file()
        assert hashlib.sha256(source.read_bytes()).hexdigest() == row['source_cif_sha256']
