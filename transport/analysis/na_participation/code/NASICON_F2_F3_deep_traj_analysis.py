#!/usr/bin/env python3
"""Read-only NASICON F2/F3 800 K trajectory audit; no MD, DFT, or ML is run.

Reuses the previously published 250-frame equilibration / 0.02-ps frame spacing,
minimum-image fractional unwrapping, and non-Na mass-weighted drift correction.
Accepts only six trajectories matching the frozen project's exact SHA-256 ledger.
Outputs compact, descriptive CSV/JSON results, never trajectory frames.

Usage:
    python NASICON_F2_F3_deep_traj_analysis.py --root "$HOME/Downloads"
Or set --root to the folder containing the original extracted trajectories or
NASICON_MD_F2_20261022.tar.gz, NASICON_MD_F3_20261022.tar.gz, and
nasicon-chgnet-raw-md-20260810.tar.gz.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import tarfile
import tempfile
import traceback
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

try:
    import numpy as np
    from ase.io.trajectory import Trajectory
except ImportError as exc:
    print("Missing a Python dependency:", exc)
    print("Activate your existing nasicon-md-replay environment, or install: python -m pip install numpy ase")
    sys.exit(2)

# Frozen ledger: publication/data_release_20261026/ESSENTIAL_45_TRAJECTORIES.csv.
# These exact fingerprints prevent ambiguous run/seed labeling.
LEDGER = [
    dict(candidate="F2", seed="20260810", archive="nasicon-chgnet-raw-md-20260810.tar.gz",
         member="chgnet/md_pilot/ga_ord04_800K/md_800K.traj", size=33644966,
         sha256="e48c1025b9a46d1d47ff9aedeb5a9c4f1440494c05d6dfe982e5d9ff611d0d53"),
    dict(candidate="F2", seed="20260811", archive="NASICON_MD_F2_20261022.tar.gz",
         member="runs/F2_800K_seed20260811/md.traj", size=33644852,
         sha256="375c52dd5d836b87dd900292be81a9f53e54139f80e3ad615852f1fad013f549"),
    dict(candidate="F2", seed="20260812", archive="NASICON_MD_F2_20261022.tar.gz",
         member="runs/F2_800K_seed20260812/md.traj", size=33644809,
         sha256="392f9e2d1c6a44dacf5f477fae8797f1f89212f08060dca44efd3bb0128307a8"),
    dict(candidate="F3", seed="20260810", archive="nasicon-chgnet-raw-md-20260810.tar.gz",
         member="chgnet/md_screen_800K/NASICON_C_0D327B5C3BFCCC7A_ORD10_800K/md.traj", size=33400729,
         sha256="6926b1f29ba08e4b0d4e8d1947d743470c9eb172682186089599839aebb332f3"),
    dict(candidate="F3", seed="20260811", archive="NASICON_MD_F3_20261022.tar.gz",
         member="runs/F3_800K_seed20260811/md.traj", size=33401230,
         sha256="4d15b989611b190d8eaa2a103d57b3a2584c5a768320869c09e9089e8947f8a9"),
    dict(candidate="F3", seed="20260812", archive="NASICON_MD_F3_20261022.tar.gz",
         member="runs/F3_800K_seed20260812/md.traj", size=33400890,
         sha256="824308d649cf22553c8e051261ae19b69c7f6488d4b79afa42ad3af75e05096f"),
]

COUNTS = {
    "F2": {"Na": 69, "Ga": 1, "Zr": 39, "Si": 48, "P": 12, "O": 240},
    "F3": {"Na": 66, "Ca": 1, "Zr": 39, "Si": 44, "P": 16, "O": 240},
}
FRAME_DT_PS = 0.02
PROD_START = 250
EXPECTED_FRAMES = 1251
LAGS_PS = (4.0, 8.0, 12.0)
CUTOFFS_A = (3.85, 3.95, 4.05)
# Predeclared common bins; all matching results are descriptive.
BIN_EDGES_A = np.array(list(np.arange(0.0, 10.0 + 0.001, 0.5)) +
                       [11.0, 12.0, 14.0, 16.0, 20.0, float("inf")])
MIN_EVENTS_PER_SEED_BIN = 20
OUT_FILES = [
    "trajectory_inventory.csv", "per_seed_metrics.csv", "displacement_matched_bins.csv",
    "matched_displacement_comparisons.csv", "frozen_baseline_check.csv",
    "run_report.json", "INTERPRETATION_GUIDE.txt",
]


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def list_local_files(root, outdir):
    if root.is_file():
        return [root]
    found = []
    for base, subdirs, files in os.walk(root, followlinks=False):
        current = Path(base)
        subdirs[:] = [d for d in subdirs if d not in {".git", ".venv", "venv", "node_modules", "__pycache__"}
                      and (current / d).resolve() != outdir.resolve()]
        for filename in files:
            low = filename.lower()
            if low.endswith(".traj") or low in {row["archive"].lower() for row in LEDGER}:
                found.append(current / filename)
    return found


def extract_verified_member(archive, row, tempdir):
    # Reads a member from a known raw archive, never edits/extracts to source.
    output = Path(tempdir) / (row["candidate"] + "_" + row["seed"] + ".traj")
    with tarfile.open(archive, mode="r:gz") as tf:
        matches = [m for m in tf.getmembers() if m.isfile() and m.size == row["size"]
                   and (m.name == row["member"] or m.name.endswith("/" + row["member"]))]
        if len(matches) != 1:
            return None
        member = tf.extractfile(matches[0])
        if member is None:
            return None
        h = hashlib.sha256()
        with output.open("wb") as dest:
            for block in iter(lambda: member.read(1024 * 1024), b""):
                h.update(block)
                dest.write(block)
        if h.hexdigest() != row["sha256"]:
            output.unlink(missing_ok=True)
            raise ValueError("Hash mismatch for " + str(archive) + ": " + row["member"])
    return output


def discover(root, outdir, tempdir):
    all_files = list_local_files(root, outdir)
    accepted = {}
    locations = {}
    rejects = []
    known_archives = {row["archive"].lower() for row in LEDGER}
    direct = [p for p in all_files if p.name.lower().endswith(".traj")]
    archives = [p for p in all_files if p.name.lower() in known_archives]
    print("Found", len(direct), "extracted .traj files and", len(archives), "known raw archives to inspect.")

    # First check extracted raw trajectories by size + SHA; never trust names alone.
    size_set = {row["size"] for row in LEDGER}
    for p in direct:
        if p.stat().st_size not in size_set:
            continue
        actual = digest_file(p)
        for row in LEDGER:
            key = (row["candidate"], row["seed"])
            if row["size"] == p.stat().st_size and row["sha256"] == actual and key not in accepted:
                accepted[key] = p
                locations[key] = str(p.relative_to(root)) if root.is_dir() else p.name
                print("Verified extracted:", *key)

    # Then check only archive basenames from the exact frozen ledger.
    for archive in archives:
        wanted = [r for r in LEDGER if r["archive"].lower() == archive.name.lower()
                  and (r["candidate"], r["seed"]) not in accepted]
        if not wanted:
            continue
        print("Checking raw archive:", archive.name, flush=True)
        try:
            for row in wanted:
                extracted = extract_verified_member(archive, row, tempdir)
                if extracted is None:
                    rejects.append(f"{archive.name}: exact {row['member']} not found")
                    continue
                key = (row["candidate"], row["seed"])
                accepted[key] = extracted
                locations[key] = (str(archive.relative_to(root)) if root.is_dir() else archive.name) + " :: " + row["member"]
                print("Verified archived:", *key, flush=True)
        except (OSError, tarfile.TarError, ValueError) as exc:
            rejects.append(f"{archive}: {exc}")

    return accepted, locations, rejects


def unwrap_positions(frames):
    # Same math as frozen transport/scripts/mechanism_preprocessing.py.
    cells = np.asarray([np.asarray(f.cell.array, dtype=float) for f in frames])
    cell0 = cells[0]
    max_cell_change = float(np.max(np.abs(cells - cell0)))
    inv_cell = np.linalg.inv(cell0)
    frac = np.asarray([np.asarray(f.positions, dtype=float) @ inv_cell for f in frames])
    unwrapped = np.empty_like(frac)
    unwrapped[0] = frac[0]
    for i in range(1, len(frames)):
        delta = frac[i] - frac[i - 1]
        delta -= np.round(delta)
        unwrapped[i] = unwrapped[i - 1] + delta
    return unwrapped @ cell0, max_cell_change, cell0, inv_cell


def remove_framework_drift(positions, frames):
    symbols = np.asarray(frames[0].get_chemical_symbols())
    framework = symbols != "Na"
    mass = np.asarray(frames[0].get_masses(), dtype=float)[framework]
    mass /= mass.sum()
    fw_com = np.sum(positions[:, framework, :] * mass[None, :, None], axis=1)
    drift = fw_com - fw_com[0]
    return positions - drift[:, None, :], symbols, drift


def read_trajectory(path, candidate):
    traj = Trajectory(str(path), "r")
    try:
        count = len(traj)
        if count != EXPECTED_FRAMES:
            raise ValueError(f"expected {EXPECTED_FRAMES} frames; found {count}")
        frames = [traj[i] for i in range(count)]
    finally:
        traj.close()
    symbols = frames[0].get_chemical_symbols()
    if Counter(symbols) != Counter(COUNTS[candidate]):
        raise ValueError(f"wrong composition: {dict(Counter(symbols))}, expected {COUNTS[candidate]}")
    for i in (1, PROD_START, count - 1):
        if frames[i].get_chemical_symbols() != symbols:
            raise ValueError(f"atom identity/order changed at frame {i}")
    return frames


def neighbor_masks(frames, na_idx, oxygen_idx, cell, inv_cell):
    # Production-only PBC distance matrices; reproduce published cutoff method.
    nprod = len(frames) - PROD_START
    shape = (nprod, len(na_idx), len(oxygen_idx))
    masks = {cut: np.empty(shape, dtype=np.bool_) for cut in CUTOFFS_A}
    for j, frame in enumerate(frames[PROD_START:]):
        frac = np.asarray(frame.positions, dtype=float) @ inv_cell
        delta = frac[oxygen_idx][None, :, :] - frac[na_idx][:, None, :]
        delta -= np.round(delta)
        dist2 = np.sum((delta @ cell) ** 2, axis=-1)
        for cutoff in CUTOFFS_A:
            masks[cutoff][j] = dist2 < cutoff * cutoff
    return masks


def summarize_events(candidate, seed, lag_ps, cutoff, radius, retention, initial, valid):
    radial = radius[valid]
    retained = retention[valid]
    r2 = radial * radial
    mean2 = float(np.mean(r2))
    mean4 = float(np.mean(r2 * r2))
    a2 = 3.0 * mean4 / (5.0 * mean2 ** 2) - 1.0 if mean2 else float("nan")
    return dict(candidate=candidate, seed=seed, temperature_K=800, lag_ps=lag_ps,
                cutoff_A=cutoff, events=int(radius.size), valid_events=int(radial.size),
                mean_initial_neighbors=float(np.mean(initial)),
                alpha2=float(a2), mean_r2_A2=mean2,
                median_r_A=float(np.median(radial)), p90_r_A=float(np.percentile(radial, 90)),
                p99_r_A=float(np.percentile(radial, 99)),
                p_r_gt_4A=float(np.mean(radial > 4)), p_r_gt_6A=float(np.mean(radial > 6)),
                p_r_gt_8A=float(np.mean(radial > 8)),
                mean_initial_O_retention=float(np.mean(retained)))


def analyze_one(path, candidate, seed):
    frames = read_trajectory(path, candidate)
    positions, max_cell_delta, cell, inv_cell = unwrap_positions(frames)
    if max_cell_delta > 1e-5:
        raise ValueError(f"NVT cell changed by {max_cell_delta:.5g} A; fixed-cell published unwrapping not valid")
    corrected, symbols, drift = remove_framework_drift(positions, frames)
    na = np.where(symbols == "Na")[0]
    oxygen = np.where(symbols == "O")[0]
    prod = corrected[PROD_START:, na, :]
    masks = neighbor_masks(frames, na, oxygen, cell, inv_cell)
    metrics = []
    binned = []
    matrices = {}
    for lag_ps in LAGS_PS:
        lag = int(round(lag_ps / FRAME_DT_PS))
        dr = prod[lag:] - prod[:-lag]
        radius = np.linalg.norm(dr, axis=2)
        bidx = np.searchsorted(BIN_EDGES_A, radius, side="right") - 1
        nbin = len(BIN_EDGES_A) - 1
        if np.any((bidx < 0) | (bidx >= nbin)):
            raise ValueError("unexpected displacement outside the specified bin edges")
        for cutoff in CUTOFFS_A:
            base = masks[cutoff]
            a = base[:-lag]
            b = base[lag:]
            initial = np.sum(a, axis=2)
            inter = np.sum(a & b, axis=2)
            valid = initial > 0
            retention = np.divide(inter, initial, out=np.full(initial.shape, np.nan, dtype=float), where=valid)
            metrics.append(summarize_events(candidate, seed, lag_ps, cutoff, radius, retention, initial, valid))
            idx = bidx[valid].ravel()
            vals = retention[valid].ravel()
            cnt = np.bincount(idx, minlength=nbin).astype(np.int64)
            sums = np.bincount(idx, weights=vals, minlength=nbin)
            matrices[(lag_ps, cutoff)] = (cnt, sums)
            for i in range(nbin):
                if cnt[i]:
                    binned.append(dict(candidate=candidate, seed=seed, lag_ps=lag_ps,
                                       cutoff_A=cutoff, displacement_lower_A=float(BIN_EDGES_A[i]),
                                       displacement_upper_A=float(BIN_EDGES_A[i+1]),
                                       event_count=int(cnt[i]), mean_initial_O_retention=float(sums[i] / cnt[i])))
    inventory = dict(candidate=candidate, seed=seed, matched_sha256=next(x["sha256"] for x in LEDGER if x["candidate"] == candidate and x["seed"] == seed),
                     frames=len(frames), production_frames=len(frames) - PROD_START,
                     atom_count=len(symbols), na_count=len(na), oxygen_count=len(oxygen),
                     max_cell_change_A=max_cell_delta,
                     final_framework_drift_A=float(np.linalg.norm(drift[-1])))
    return inventory, metrics, binned, matrices


def matched_comparisons(matrices, available):
    """Standardize F2/F3 oxygen retention to the same displacement-bin frequencies.

    Eligible bins have >=20 events for EVERY individual seed in both materials.
    Bin weights average the two candidate-specific displacement distributions,
    then renormalize over bins of shared support. Not an independent replication,
    statistical test, causal effect, or population-level uncertainty estimate.
    """
    rows = []
    runs_to_compare = {"original_two": ("20260811", "20260812"),
                       "all_three": ("20260810", "20260811", "20260812")}
    for label, seeds in runs_to_compare.items():
        if not all((c, s) in available for c in ("F2", "F3") for s in seeds):
            continue
        for lag_ps in LAGS_PS:
            for cutoff in CUTOFFS_A:
                by_c = {}
                for c in ("F2", "F3"):
                    individual = [matrices[(c, s, lag_ps, cutoff)] for s in seeds]
                    count = np.array([arr[0] for arr in individual])
                    sums = np.array([arr[1] for arr in individual])
                    total_count = np.sum(count, axis=0)
                    total_sum = np.sum(sums, axis=0)
                    by_c[c] = (count, sums, total_count, total_sum)
                f2 = by_c["F2"]
                f3 = by_c["F3"]
                eligible = (np.all(f2[0] >= MIN_EVENTS_PER_SEED_BIN, axis=0)
                            & np.all(f3[0] >= MIN_EVENTS_PER_SEED_BIN, axis=0))
                if not eligible.any():
                    continue
                p2 = f2[2] / np.sum(f2[2])
                p3 = f3[2] / np.sum(f3[2])
                w0 = 0.5 * (p2 + p3)
                w = np.where(eligible, w0, 0)
                w /= w.sum()
                avg2 = np.divide(f2[3], f2[2], out=np.zeros_like(f2[3]), where=f2[2] > 0)
                avg3 = np.divide(f3[3], f3[2], out=np.zeros_like(f3[3]), where=f3[2] > 0)
                r2 = float(np.sum(w * avg2))
                r3 = float(np.sum(w * avg3))
                raw2 = float(np.sum(f2[3]) / np.sum(f2[2]))
                raw3 = float(np.sum(f3[3]) / np.sum(f3[2]))
                row = dict(seed_set=label, seeds="/".join(seeds), lag_ps=lag_ps, cutoff_A=cutoff,
                           n_shared_bins=int(np.sum(eligible)),
                           f2_support_fraction=float(np.sum(p2[eligible])),
                           f3_support_fraction=float(np.sum(p3[eligible])),
                           observed_f2_retention=raw2, observed_f3_retention=raw3,
                           observed_delta_f3_minus_f2=raw3-raw2,
                           displacement_matched_f2_retention=r2,
                           displacement_matched_f3_retention=r3,
                           displacement_matched_delta_f3_minus_f2=r3-r2)
                # Direction of each seed after matching on the same pooled reference weights.
                per_seed = {}
                for c in ("F2", "F3"):
                    for j, s in enumerate(seeds):
                        cnt, sums = by_c[c][0][j], by_c[c][1][j]
                        cond = np.divide(sums, cnt, out=np.zeros_like(sums), where=cnt > 0)
                        per_seed[(c, s)] = float(np.sum(w * cond))
                        row[c.lower() + "_" + s + "_matched_retention"] = per_seed[(c, s)]
                row["all_pairwise_seed_deltas_negative"] = all(
                    per_seed[("F3", s3)] < per_seed[("F2", s2)] for s2 in seeds for s3 in seeds)
                rows.append(row)
    return rows


def baseline_audit(metrics):
    # Published SI Table S47, 8 ps, based on exactly these two October seeds.
    expected = {
        ("F2", "20260811"): (0.742, 0.1394),
        ("F2", "20260812"): (0.763, 0.1076),
        ("F3", "20260811"): (1.085, 0.1836),
        ("F3", "20260812"): (1.229, 0.2096),
    }
    rows = []
    for item in metrics:
        key = (item["candidate"], item["seed"])
        if key not in expected or item["lag_ps"] != 8.0 or item["cutoff_A"] != 3.95:
            continue
        a2, p4 = expected[key]
        da = abs(item["alpha2"] - a2)
        dp = abs(item["p_r_gt_4A"] - p4)
        rows.append(dict(candidate=key[0], seed=key[1], observed_alpha2=item["alpha2"],
                         published_alpha2_rounded=a2, abs_alpha2_diff=da,
                         observed_p_gt4=item["p_r_gt_4A"], published_p_gt4_rounded=p4,
                         abs_p_gt4_diff=dp, pass_rounded_control=(da <= 0.002 and dp <= 0.0002)))
    return rows


def csv_write(path, rows):
    if not rows:
        path.write_text("NO_ROWS\n", encoding="utf-8")
        return
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_guide(path):
    path.write_text("""NASICON F2/F3 800 K: independent archived-trajectory audit

This package contains no raw trajectory coordinates and changes no original files.
Review the generated ZIP and interpretation guide alongside the scientific evidence.

FILES
- trajectory_inventory.csv: exact SHA-256-matched source, composition, frame/cell QC.
- per_seed_metrics.csv: lag-specific Na displacement, alpha2, and original O-neighbor retention.
- displacement_matched_bins.csv: E[retention | Na displacement bin], per seed, cutoff and lag.
- matched_displacement_comparisons.csv: raw F3-F2 retention contrast versus a comparison
  standardized to identical displacement-bin weights on shared support. Both the original
  two-seed and all-three-seed results appear when all six runs are found.
- frozen_baseline_check.csv: compares the two October 8-ps trajectories against rounded
  values already reported in SI Table S47; these should pass before new interpretation.
- run_report.json: provenance and missing/mismatched-input warnings.

WHAT THIS CAN TEST
1. Does the seed-20260810 trajectory support the 20260811/12 displacement-tail finding?
2. Does the F2/F3 oxygen-neighbor retention contrast remain after matching the sampled
   Na displacement distribution, at 4, 8, and 12 ps and cutoffs 3.85, 3.95, 4.05 A?
3. How much F2/F3 displacement support overlaps? If small, do not interpret the
   matched estimate as a robust general comparison.

CRITICAL INTERPRETATION RULES
- One seed is one velocity replicate; different time origins and Na ions are correlated.
- A bin count of thousands is NOT thousands of independent replicated materials.
- Only one fixed occupational configuration per composition was sampled.
- F2 and F3 change dopant, Na loading and Si/P simultaneously.
- Conditioning on displacement is DESCRIPTIVE, not a causal adjustment.
- If the August seed is different in preparation/structure, keep both the original-two
  and all-three comparisons separate and scrutinize structural setup before pooling.
- Matching uses fixed 0.5 A bins through 10 A (coarser above) and requires 20 events
  in every individual seed/candidate in a bin. Shared-support coverage is reported.
- Fixed-cell unwrapping and the fractional-coordinate minimum image match the
  historical source data analysis, not a new benchmark of migration mechanisms.
- 20 ps CHGNet-MD does NOT establish long-time transport, conductivity, or barriers.
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Read-only, SHA-verified F2/F3 local MD postprocessing")
    parser.add_argument("--root", type=Path, default=Path.home() / "Downloads", help="folder containing raw archives or extracted .traj files")
    parser.add_argument("--out", type=Path, default=Path.home() / "Desktop" / "NASICON_F2_F3_DEEP_RESULTS", help="separate output folder")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    out = args.out.expanduser().resolve()
    if not root.exists():
        parser.error("--root does not exist: " + str(root))
    if root == out:
        parser.error("input and output must be in separate folders")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(script_version="2026-10-26_f2f3_deep_1", created_utc=datetime.now(timezone.utc).isoformat(),
                  method="frozen 250-frame equilibration, dt=0.02ps, non-Na framework drift correction",
                  expected_runs=6, frame_count=1251, cutoff_A=list(CUTOFFS_A), lag_ps=list(LAGS_PS),
                  selected_sha256={r["candidate"] + "_" + r["seed"]: r["sha256"] for r in LEDGER},
                  rejected=[], missing=[], errors=[])
    inventory_rows = []
    metrics_rows = []
    bin_rows = []
    matrices = {}
    with tempfile.TemporaryDirectory(prefix="nasicon_verified_tmp_", dir=out) as tempdir:
        available, locations, warnings = discover(root, out, tempdir)
        report["rejected"].extend(warnings)
        for row in LEDGER:
            c, s = row["candidate"], row["seed"]
            key = (c, s)
            if key not in available:
                report["missing"].append(c + "_" + s)
                print("NOT FOUND:", c, s)
                continue
            print("Analyzing", c, s, "(800 K); 4/8/12 ps and 3 cutoff values", flush=True)
            try:
                info, metrics, bins, result = analyze_one(available[key], c, s)
                info["source_relative"] = locations[key]
                inventory_rows.append(info)
                metrics_rows.extend(metrics)
                bin_rows.extend(bins)
                for (lag_ps, cutoff), values in result.items():
                    matrices[(c, s, lag_ps, cutoff)] = values
            except Exception as exc:
                report["errors"].append(c + "_" + s + ": " + str(exc))
                print("ERROR:", c, s, str(exc), flush=True)
                traceback.print_exc()

    good = {(i["candidate"], i["seed"]) for i in inventory_rows}
    matched = matched_comparisons(matrices, good)
    baseline = baseline_audit(metrics_rows)
    report["processed"] = [c + "_" + s for c, s in sorted(good)]
    report["total_verified_and_analyzed"] = len(good)
    report["baseline_checks_pass"] = bool(len(baseline) == 4 and all(x["pass_rounded_control"] for x in baseline))
    report["three_seed_complete"] = len(good) == 6
    report["two_seed_complete"] = all((c, s) in good for c in ("F2", "F3") for s in ("20260811", "20260812"))
    report["interpretation_warning"] = "Descriptive, correlated time origins, fixed occupational orderings and nonfactorial F2/F3 compositions."
    csv_write(out / "trajectory_inventory.csv", inventory_rows)
    csv_write(out / "per_seed_metrics.csv", metrics_rows)
    csv_write(out / "displacement_matched_bins.csv", bin_rows)
    csv_write(out / "matched_displacement_comparisons.csv", matched)
    csv_write(out / "frozen_baseline_check.csv", baseline)
    (out / "run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_guide(out / "INTERPRETATION_GUIDE.txt")
    zip_path = out / "NASICON_F2_F3_ANALYSIS_RESULTS.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for filename in OUT_FILES:
            z.write(out / filename, arcname=filename)
    print("\nCOMPLETED", len(good), "of 6 SHA-matched trajectories")
    print("Original two-seed controls passed:", report["baseline_checks_pass"])
    print("Three-seed comparison complete:", report["three_seed_complete"])
    if report["missing"]:
        print("Missing:", ", ".join(report["missing"]))
    if report["errors"]:
        print("Errors:", *report["errors"], sep="\n  ")
    print("\nAnalysis results ZIP:")
    print(zip_path)
    if not report["baseline_checks_pass"]:
        print("WARNING: Original two-seed published values did not all reproduce; investigate before scientific claims.")
    if len(good) < 4:
        sys.exit(3)


if __name__ == "__main__":
    main()
