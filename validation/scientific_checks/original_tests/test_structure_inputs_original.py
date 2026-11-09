from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def test_structure_registry():
    reg = pd.read_csv(
        ROOT
        / "structures/explicit_100/structure_registry.csv"
    )

    assert len(reg) == 100
    assert reg.candidate_id.nunique() == 10

    counts = reg.groupby("candidate_id").size()

    assert (counts == 10).all()


def test_structure_file_counts():
    assert len(
        list(
            (
                ROOT
                / "structures/explicit_100/cif"
            ).glob("*.cif")
        )
    ) == 100

    assert len(
        list(
            (
                ROOT
                / "structures/explicit_100/occupation_maps"
            ).glob("*.json")
        )
    ) == 100
