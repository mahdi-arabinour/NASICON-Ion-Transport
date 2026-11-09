#!/usr/bin/env python3

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase.io.trajectory import Trajectory
from chgnet.model.dynamics import MolecularDynamics
from chgnet.model.model import CHGNet
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

ROOT = Path(__file__).resolve().parents[4]
RESULTS = ROOT / "chgnet" / "static" / "results"
OUT = ROOT / "chgnet" / "md_800K" / "runs" / "pilot" / "ga_ord04_800K"

CID = "NASICON_C_93B191BDB2A419C1"
ORDERING = "ORD04"

CHECKPOINT = "0.3.0"
START_T = 300
TARGET_T = 800
TIMESTEP_FS = 2.0
TAUT_FS = 200.0
EQUIL_PS = 5.0
PROD_PS = 20.0
TOTAL_PS = EQUIL_PS + PROD_PS
STEPS = int(TOTAL_PS * 1000 / TIMESTEP_FS)
LOGINTERVAL = 10
SEED = 20260810


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


OUT.mkdir(parents=True, exist_ok=True)

candidate = pd.read_csv(
    RESULTS / "candidate_ordering_summary.csv"
)
relax = pd.read_csv(
    RESULTS / "relaxation_summary.csv"
)

c = candidate[candidate["candidate_id"] == CID].iloc[0]

if c["best_ordering_id_within_composition"] != ORDERING:
    raise RuntimeError(
        "Expected Ga best ordering ORD04; refusing to continue."
    )

sid = c["best_structure_id_within_composition"]
r = relax[relax["structure_id"] == sid].iloc[0]

if r["relax_status"] != "CONVERGED_QC_PASS":
    raise RuntimeError(
        f"Input must be CONVERGED_QC_PASS, got {r['relax_status']}"
    )

cif = Path(str(r["relaxed_cif"]))
if not cif.is_absolute():
    cif = ROOT / cif

if not cif.exists():
    raise FileNotFoundError(cif)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

traj_file = OUT / "md_800K.traj"
log_file = OUT / "md_800K.log"
marker = OUT / "PILOT_COMPLETE.json"

if marker.exists():
    raise RuntimeError("Pilot already marked complete.")

if traj_file.exists():
    raise RuntimeError(
        "Existing trajectory found. Refusing to overwrite."
    )

structure = Structure.from_file(cif)

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

metadata = {
    "candidate_id": CID,
    "formula": str(c["formula"]),
    "structure_id": str(sid),
    "ordering_id": ORDERING,
    "input_relax_status": str(r["relax_status"]),
    "input_final_fmax_eV_A": float(r["final_fmax_eV_A"]),
    "input_cif": str(cif),
    "input_sha256": sha256(cif),
    "atom_count": len(structure),
    "checkpoint": CHECKPOINT,
    "ensemble": "NVT",
    "thermostat": "Berendsen",
    "starting_temperature_K": START_T,
    "target_temperature_K": TARGET_T,
    "timestep_fs": TIMESTEP_FS,
    "taut_fs": TAUT_FS,
    "equilibration_ps": EQUIL_PS,
    "production_ps": PROD_PS,
    "total_ps": TOTAL_PS,
    "steps": STEPS,
    "loginterval": LOGINTERVAL,
    "seed": SEED,
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
}

with open(OUT / "md_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("=" * 70)
print("CHGNet-MD PILOT")
print("=" * 70)
print("formula:       ", c["formula"])
print("ordering:      ", ORDERING)
print("status:        ", r["relax_status"])
print("fmax:          ", r["final_fmax_eV_A"])
print("atoms:         ", len(structure))
print("checkpoint:    ", CHECKPOINT)
print("ensemble:       NVT / Berendsen")
print("temperature:   ", TARGET_T, "K")
print("timestep:      ", TIMESTEP_FS, "fs")
print("equilibration: ", EQUIL_PS, "ps")
print("production:    ", PROD_PS, "ps")
print("total:         ", TOTAL_PS, "ps")
print("steps:         ", STEPS)
print("GPU:           ", torch.cuda.get_device_name(0))
print("=" * 70)

print("\nLoading CHGNet 0.3.0...")
model = CHGNet.load(model_name=CHECKPOINT)

md = MolecularDynamics(
    atoms=structure,
    model=model,
    ensemble="nvt",
    thermostat="Berendsen",
    temperature=TARGET_T,
    starting_temperature=START_T,
    timestep=TIMESTEP_FS,
    taut=TAUT_FS,
    trajectory=str(traj_file),
    logfile=str(log_file),
    loginterval=LOGINTERVAL,
    append_trajectory=False,
    use_device="cuda",
)

print(f"\nSTARTING {STEPS} STEPS ({TOTAL_PS} ps)", flush=True)

t0 = time.time()
md.run(STEPS)
wall_s = time.time() - t0

traj = Trajectory(str(traj_file))
if len(traj) == 0:
    raise RuntimeError("Trajectory empty")

final = AseAtomsAdaptor.get_structure(traj[-1])
final.to(filename=str(OUT / "final_structure_800K.cif"))

complete = {
    "status": "COMPLETE",
    "candidate_id": CID,
    "structure_id": str(sid),
    "ordering_id": ORDERING,
    "trajectory_frames": len(traj),
    "total_steps": STEPS,
    "total_ps": TOTAL_PS,
    "wall_s": wall_s,
}

with open(marker, "w") as f:
    json.dump(complete, f, indent=2)

print("\nPILOT COMPLETE")
print(json.dumps(complete, indent=2))
