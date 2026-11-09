#!/usr/bin/env python3

"""Validated trajectory preprocessing reused for F2/F3 800 K mechanism analysis.

Source: transport/scripts/replicate_analyzer_base.py
Source SHA256: 888a03bbcae17ecb1b218c5f7c732195af0e17d6d3f4cf84e19953521e478de7
The scientific logic of unwrap_positions() and remove_framework_drift() is copied unchanged.
"""

import numpy as np

def unwrap_positions(frames):
    cells = np.array(
        [
            np.asarray(
                frame.cell.array
            )
            for frame in frames
        ]
    )

    cell0 = cells[0]

    max_cell_change = float(
        np.max(
            np.abs(
                cells - cell0
            )
        )
    )

    inv_cell = np.linalg.inv(
        cell0
    )

    frac = np.array(
        [
            np.asarray(
                frame.positions
            )
            @ inv_cell
            for frame in frames
        ]
    )

    unwrapped = np.empty_like(
        frac
    )

    unwrapped[0] = frac[0]

    for i in range(
        1,
        len(frames),
    ):
        delta = (
            frac[i]
            - frac[i - 1]
        )

        delta -= np.round(
            delta
        )

        unwrapped[i] = (
            unwrapped[i - 1]
            + delta
        )

    return (
        unwrapped @ cell0,
        max_cell_change,
    )


def remove_framework_drift(
    positions,
    frames,
):
    symbols = np.array(
        frames[0]
        .get_chemical_symbols()
    )

    framework = (
        symbols != "Na"
    )

    masses = np.asarray(
        frames[0].get_masses(),
        dtype=float,
    )

    fw_mass = masses[
        framework
    ]

    fw_mass = (
        fw_mass
        / fw_mass.sum()
    )

    fw_com = np.sum(
        positions[
            :,
            framework,
            :
        ]
        * fw_mass[
            None,
            :,
            None,
        ],
        axis=1,
    )

    drift = (
        fw_com
        - fw_com[0]
    )

    corrected = (
        positions
        - drift[:, None, :]
    )

    return (
        corrected,
        symbols,
        drift,
    )


