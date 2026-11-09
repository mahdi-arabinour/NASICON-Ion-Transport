from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml" / "scripts"))

from chemistry import parse_formula, composition_to_features
from modeling import FEATURES


def test_dataset_integrity():
    df = pd.read_csv(
        ROOT / "data/curated/analysis_dataset.csv"
    )

    assert len(df) == 107
    assert df.composition_key.nunique() == 107
    assert df.log10_sigma.notna().all()

    assert np.allclose(
        np.log10(df.sigma.astype(float)),
        df.log10_sigma.astype(float),
        rtol=0,
        atol=1e-10,
    )


def test_feature_reconstruction():
    df = pd.read_csv(
        ROOT / "data/curated/analysis_dataset.csv"
    )

    ref = pd.read_csv(
        ROOT
        / "tests/ml/reference/frozen_feature_values.csv"
    ).set_index("composition_key")

    for _, row in df.iterrows():
        feat = composition_to_features(
            parse_formula(row.composition)
        )

        for feature in FEATURES:
            assert (
                abs(
                    float(feat[feature])
                    - float(
                        ref.loc[
                            row.composition_key,
                            feature,
                        ]
                    )
                )
                < 1e-10
            )


def test_reference_features_include_three_additional_formula_cases():
    from chemistry import parse_composition_key

    reference = pd.read_csv(
        ROOT / 'tests/ml/reference/frozen_feature_values.csv'
    ).set_index('composition_key')
    training = pd.read_csv(ROOT / 'data/curated/analysis_dataset.csv')
    extras = reference.drop(training.composition_key)
    assert len(reference) == 110
    assert len(extras) == 3
    for key, row in extras.iterrows():
        computed = composition_to_features(parse_composition_key(key))
        for feature in FEATURES:
            assert abs(float(computed[feature]) - float(row[feature])) < 1e-10
