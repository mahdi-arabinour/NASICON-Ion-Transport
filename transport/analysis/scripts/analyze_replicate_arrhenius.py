#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(
    os.environ.get(
        "NASICON_PIPELINE_ROOT",
        str(Path(__file__).resolve().parents[2]),
    )
).resolve()

WORK = Path(
    os.environ.get(
        "NASICON_TRANSPORT_ROOT",
        str(REPO_ROOT / "transport"),
    )
).resolve()

INPUT = WORK / "results" / "replicate_md_45_run_combined.csv"
OUTPUT = WORK / "results" / "replicate_md_seed_level_arrhenius.csv"

KB_EV_K = 8.617333262145e-5

df = pd.read_csv(INPUT)

rows = []

for (finalist, seed), g in df.groupby(["finalist", "seed"]):
    g = g.sort_values("target_temperature_K").copy()

    if len(g) != 3:
        raise RuntimeError(
            f"{finalist} seed {seed}: expected 3 temperatures, found {len(g)}"
        )

    if set(g["target_temperature_K"]) != {600.0, 800.0, 1000.0}:
        raise RuntimeError(
            f"{finalist} seed {seed}: incomplete temperature set"
        )

    if not (
        g["sampling_assessment"]
        == "PRELIMINARY_DIFFUSION_SIGNAL_USABLE"
    ).all():
        raise RuntimeError(
            f"{finalist} seed {seed}: one or more diffusion runs failed QC"
        )

    temperature = g["production_temperature_mean_K"].to_numpy(dtype=float)
    diffusion = g["D_Na_cm2_s"].to_numpy(dtype=float)

    x = 1.0 / temperature
    y = np.log(diffusion)

    slope, intercept = np.polyfit(x, y, 1)
    y_fit = slope * x + intercept

    ss_res = float(np.sum((y - y_fit) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    ea_ev = float(-slope * KB_EV_K)

    reportable = bool(
        np.isfinite(ea_ev)
        and ea_ev > 0
        and np.isfinite(r2)
        and r2 >= 0.90
    )

    rows.append(
        {
            "finalist": finalist,
            "seed": int(seed),
            "T600_mean_K": float(temperature[0]),
            "T800_mean_K": float(temperature[1]),
            "T1000_mean_K": float(temperature[2]),
            "D600_cm2_s": float(diffusion[0]),
            "D800_cm2_s": float(diffusion[1]),
            "D1000_cm2_s": float(diffusion[2]),
            "Ea_eV": ea_ev,
            "arrhenius_R2": r2,
            "reportable": reportable,
        }
    )

out = pd.DataFrame(rows).sort_values(["finalist", "seed"])

if len(out) != 15:
    raise RuntimeError(f"Expected 15 seed-level fits, found {len(out)}")

out.to_csv(OUTPUT, index=False)

print("SEED_LEVEL_FITS=", len(out))
print("REPORTABLE=", int(out["reportable"].sum()))
print()
print(
    out[
        [
            "finalist",
            "seed",
            "Ea_eV",
            "arrhenius_R2",
            "reportable",
        ]
    ].to_string(index=False)
)
print()
print("OUTPUT=", OUTPUT)
