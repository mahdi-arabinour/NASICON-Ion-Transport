#!/usr/bin/env python3
"""NASICON F2/F3: identify persistent versus seed-specific mobile Na sites.

Read-only postprocessing of the SAME six SHA-256-verified 800 K trajectories.
No new MD/DFT/CHGNet calculations. No claims of dopant causality, mechanisms,
independent experimental samples, or experimental conductivity.

Prerequisites: numpy, ase, and NASICON_F2_F3_deep_traj_analysis.py alongside
this script. Run in the existing (nasicon-md-replay) Conda environment:

    python "$HOME/Downloads/NASICON_F2_F3_site_mobility_audit.py" --root "$HOME/Projects/Mahdi"

Outputs a small text report and CSVs on the Desktop. Source files are not edited.
"""

import argparse
import csv
import importlib.util
import math
import sys
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np

CANDIDATES = ("F2", "F3")
SEEDS = ("20260810", "20260811", "20260812")
LAGS = (4, 8, 12)
TOP_FRACTION = 0.10
CLUSTER_NULL_SAMPLES = 1500


def import_deep(script):
    if not script.is_file():
        raise FileNotFoundError("Please put NASICON_F2_F3_deep_traj_analysis.py beside this script")
    spec = importlib.util.spec_from_file_location("f2f3_deep_ledger", str(script))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def csv_write(path, rows):
    if not rows:
        raise ValueError("No data to write: " + str(path))
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ranks(v):
    """Average ranks, including ties, to define Spearman correlation."""
    v = np.asarray(v, dtype=float)
    order = np.argsort(v, kind="stable")
    sorted_v = v[order]
    result = np.empty(len(v), dtype=float)
    lo = 0
    while lo < len(v):
        hi = lo + 1
        while hi < len(v) and sorted_v[hi] == sorted_v[lo]:
            hi += 1
        result[order[lo:hi]] = ((lo + 1) + hi) / 2.0
        lo = hi
    return result


def rho(a, b):
    ra = ranks(a)
    rb = ranks(b)
    if np.std(ra) < 1e-14 or np.std(rb) < 1e-14:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def mic_norm(a, b, cell, inv_cell):
    """Minimum-image Euclidean distance, fixed simulation cell."""
    d = (np.asarray(a) - np.asarray(b)) @ inv_cell
    d -= np.round(d)
    xyz = d @ cell
    return np.linalg.norm(xyz, axis=-1)


def top_set(values, k):
    # Exact deterministic top-k; ties broken by stable index sort.
    return set(map(int, np.argsort(np.asarray(values), kind="stable")[-k:]))


def average_top_pair_distance(indices, coordinates, cell, inv_cell):
    order = sorted(indices)
    if len(order) < 2:
        return float("nan")
    v1 = coordinates[np.array([a for a, b in combinations(order, 2)])]
    v2 = coordinates[np.array([b for a, b in combinations(order, 2)])]
    return float(np.mean(mic_norm(v1, v2, cell, inv_cell)))


def spatial_null(coords, k, cell, inv_cell, rng, n=CLUSTER_NULL_SAMPLES):
    vals = np.empty(n, dtype=float)
    for j in range(n):
        chosen = set(map(int, rng.choice(len(coords), size=k, replace=False)))
        vals[j] = average_top_pair_distance(chosen, coords, cell, inv_cell)
    return np.quantile(vals, [0.025, 0.5, 0.975])


def summary_one(mod, path, candidate, seed):
    frames = mod.read_trajectory(path, candidate)
    start = frames[0]
    cell = np.asarray(start.cell.array, dtype=float)
    inv_cell = np.linalg.inv(cell)
    symbols = np.array(start.get_chemical_symbols())
    na_idx = np.flatnonzero(symbols == "Na")
    dopant = "Ga" if candidate == "F2" else "Ca"
    dopant_idx = np.flatnonzero(symbols == dopant)
    if len(dopant_idx) != 1:
        raise RuntimeError(f"Expected precisely one {dopant} in {candidate}")
    first_na = np.asarray(start.positions[na_idx], dtype=float)
    dopant_xyz = np.asarray(start.positions[dopant_idx[0]], dtype=float)
    start_na_dopant = mic_norm(first_na, dopant_xyz, cell, inv_cell)

    unwrapped, max_delta, cell2, _ = mod.unwrap_positions(frames)
    if max_delta > 1e-5 or not np.allclose(cell, cell2):
        raise RuntimeError(f"Cell change detected for {candidate}/{seed}; stop and audit")
    corrected, symbols_again, drift = mod.remove_framework_drift(unwrapped, frames)
    if not np.array_equal(symbols, symbols_again):
        raise RuntimeError("Atom IDs changed during preprocessing")
    prod = corrected[mod.PROD_START:, na_idx, :]
    n_na = len(na_idx)
    results = {}
    checks = {}
    for lag_ps in LAGS:
        lag_frames = int(round(lag_ps/mod.FRAME_DT_PS))
        dvec = prod[lag_frames:] - prod[:-lag_frames]
        r2 = np.einsum("ijk,ijk->ij", dvec, dvec)
        r = np.sqrt(r2)
        results[lag_ps] = dict(
            n_origins=len(r),
            msd_by_na=np.mean(r2, axis=0),
            p6_by_na=np.mean(r > 6.0, axis=0),
            p8_by_na=np.mean(r > 8.0, axis=0),
            n6_by_na=np.sum(r > 6.0, axis=0).astype(int),
            n8_by_na=np.sum(r > 8.0, axis=0).astype(int),
            global_p8=float(np.mean(r > 8.0)),
            alpha2=float(3*np.mean(r2**2)/(5*np.mean(r2)**2)-1),
        )
        if any(np.any(~np.isfinite(a)) for a in (results[lag_ps]['msd_by_na'], results[lag_ps]['p8_by_na'])):
            raise RuntimeError("Nonfinite mobility metrics")
    return dict(candidate=candidate, seed=seed, symbols=symbols, cell=cell,
                inv_cell=inv_cell, first_na=first_na, dopant_xyz=dopant_xyz,
                dopant_distance=start_na_dopant, n_na=n_na, results=results)


def check_initial_sites(recs, candidate):
    ref = recs[(candidate, SEEDS[0])]
    for seed in SEEDS[1:]:
        x = recs[(candidate, seed)]
        if x["n_na"] != ref["n_na"] or not np.array_equal(x["symbols"], ref["symbols"]):
            raise RuntimeError(f"Atom order/composition not identical across {candidate} seeds")
        if not np.allclose(x['cell'], ref['cell'], atol=1e-5, rtol=0):
            raise RuntimeError(f"Different initial cell for {candidate} {seed}")
        d = mic_norm(ref['first_na'], x['first_na'], ref['cell'], ref['inv_cell'])
        dd = float(mic_norm(ref['dopant_xyz'], x['dopant_xyz'], ref['cell'], ref['inv_cell']))
        if float(np.max(d)) > 0.001 or dd > 0.001:
            raise RuntimeError(f"Initial Na/dopant positions differ in {candidate}: "
                               f"max Na delta={np.max(d):g} A, dopant delta={dd:g} A. "
                               "Do NOT compare indexed mobile ions across seeds.")
    return ref


def do_science(recs, baseline_errors):
    site_rows, pair_rows, summary_rows, text_lines = [], [], [], []
    rng = np.random.default_rng(20261026)
    text_lines.extend([
        "NASICON F2/F3: STRUCTURE-ASSOCIATED vs SEED-SPECIFIC Na MOBILITY",
        "Read-only reanalysis of 6 SHA-256-matched 800 K trajectories (20 ps production).",
        "Per-ion mobility is evaluated over correlated lagged time origins; each candidate",
        "has ONE occupational configuration and THREE velocity seeds, not 3 materials.",
        "Published 8-ps rare-event controls: " + ("PASS" if not baseline_errors else "FAIL"), "",
    ])
    for cand in CANDIDATES:
        ref = check_initial_sites(recs, cand)
        n = ref['n_na']
        k = max(5, int(math.ceil(TOP_FRACTION*n)))
        coord = ref['first_na']
        cell = ref['cell']
        inv_cell = ref['inv_cell']
        dsite = ref['dopant_distance']
        text_lines.append(f"{cand}: {n} Na ions, top-{k} most-mobile (10% rule), initial geometry IDENTICAL across seeds")
        for lag_ps in LAGS:
            msd = {seed:recs[(cand,seed)]['results'][lag_ps]['msd_by_na'] for seed in SEEDS}
            p6 = {seed:recs[(cand,seed)]['results'][lag_ps]['p6_by_na'] for seed in SEEDS}
            p8 = {seed:recs[(cand,seed)]['results'][lag_ps]['p8_by_na'] for seed in SEEDS}
            top = {seed:top_set(msd[seed], k) for seed in SEEDS}
            common = set.intersection(*(top[s] for s in SEEDS))
            union = set.union(*(top[s] for s in SEEDS))
            avg_msd = np.mean([msd[s] for s in SEEDS], axis=0)
            avg_top = top_set(avg_msd, k)
            avg_top_dist = float(np.mean(dsite[list(sorted(avg_top))]))
            overall_dist = float(np.mean(dsite))
            # Under label-exchangeability, mean triple top-k overlap is k^3 / n^2.
            expected_triple = k**3 / n**2
            pair_overlaps = []
            for s1, s2 in combinations(SEEDS,2):
                observed = len(top[s1] & top[s2])
                pair_overlaps.append(observed)
                pair_rows.append(dict(candidate=cand,lag_ps=lag_ps,seed1=s1,seed2=s2,
                    spearman_msd=rho(msd[s1],msd[s2]),
                    spearman_gt6_fraction=rho(p6[s1],p6[s2]),
                    observed_topk_overlap=observed,expected_topk_overlap_random=k*k/n,
                    topk_size=k,na_count=n))
            distnull = spatial_null(coord,k,cell,inv_cell,rng)
            observed_clustering = average_top_pair_distance(avg_top,coord,cell,inv_cell)
            row=dict(candidate=cand,lag_ps=lag_ps,na_count=n,topk_size=k,
                three_seed_common_topk=len(common),
                random_mean_three_seed_common_topk=expected_triple,
                three_seed_topk_union=len(union),
                mean_pair_topk_overlap=float(np.mean(pair_overlaps)),
                random_mean_pair_topk_overlap=k*k/n,
                mean_across_seed_msd_spearman=float(np.mean([
                   z['spearman_msd'] for z in pair_rows if z['candidate']==cand and z['lag_ps']==lag_ps])),
                spearman_mean_msd_vs_dopant_distance=rho(avg_msd,dsite),
                mean_initial_dopant_distance_topk=avg_top_dist,
                mean_initial_dopant_distance_all=overall_dist,
                mean_pair_distance_topk=observed_clustering,
                randomized_pair_distance_p025=float(distnull[0]),
                randomized_pair_distance_median=float(distnull[1]),
                randomized_pair_distance_p975=float(distnull[2]))
            summary_rows.append(row)
            text_lines.append(f"  Lag {lag_ps} ps: top-{k} overlap across all three seeds {len(common)} "
                              f"(random-label expectation {expected_triple:.2f}); "
                              f"pair overlap {np.mean(pair_overlaps):.2f} (expected {k*k/n:.2f})")
            text_lines.append(f"    Cross-seed mean Spearman (per-ion MSD) "
                              f"{row['mean_across_seed_msd_spearman']:+.3f}; "
                              f"near-dopant distance correlation {row['spearman_mean_msd_vs_dopant_distance']:+.3f}")
            text_lines.append(f"    Mean initial dopant distance: top mobile {avg_top_dist:.2f} A "
                              f"vs all Na {overall_dist:.2f} A")
            text_lines.append(f"    Top-mobile spatial pair distance {observed_clustering:.2f} A; "
                              f"random site-set 95% range [{distnull[0]:.2f},{distnull[2]:.2f}] A")
            for seed in SEEDS:
                v = recs[(cand,seed)]['results'][lag_ps]
                for j in range(n):
                    site_rows.append(dict(candidate=cand,seed=seed,lag_ps=lag_ps,na_index_in_species=j,
                        initial_dopant_distance_A=float(dsite[j]),
                        mean_square_displacement_A2=float(v['msd_by_na'][j]),
                        fraction_displacements_gt6A=float(v['p6_by_na'][j]),
                        fraction_displacements_gt8A=float(v['p8_by_na'][j]),
                        n_events_gt6A=int(v['n6_by_na'][j]),
                        n_events_gt8A=int(v['n8_by_na'][j]),
                        top_decile_by_msd=int(j in top[seed]),
                        top_decile_by_seed_mean_msd=int(j in avg_top),
                        in_all_three_top_decile=int(j in common)))
        text_lines.append("  8-ps >8A participating Na ion IDs (zero-based within Na species):")
        for seed in SEEDS:
            v = recs[(cand,seed)]['results'][8]
            ids = np.flatnonzero(v['n8_by_na'] > 0)
            text_lines.append(f"    {seed}: {','.join(map(str, ids)) or '(none)'}; "
                              f"alpha2={v['alpha2']:.3f}; P>8A={100*v['global_p8']:.3f}%")
        hit8 = [set(map(int,np.flatnonzero(recs[(cand,s)]['results'][8]['n8_by_na']>0))) for s in SEEDS]
        text_lines.append("    >8A active-Na overlap across ALL three seeds: " +
                         str(len(set.intersection(*hit8))))
        text_lines.append("")
    text_lines.extend([
        "INTERPRETATION:",
        "- Cross-seed recurring high-mobility Na indices could indicate structural",
        "  site-associated propensity within ONE fixed occupational configuration.",
        "- Low overlap or weak correlations instead support seed-specific finite-time",
        "  intermittency; neither case establishes a unique hop path or material rate.",
        "- Dopant-distance correlations and random site-set contrasts are EXPLORATORY,",
        "  not dopant effects: all ions share one periodic substitution configuration.",
        "- The full F2/F3 compositions differ in dopant, Na content and Si/P together.",
        "- Overlapping origins, identical initial positions and few seeds prevent",
        "  ordinary material-level confidence intervals; random-label expectations are",
        "  descriptive references, not inference under a rigorous stochastic null.",
        "- This does not validate intersite hopping, diffusion convergence, or 25C",
        "  conductivity; no new simulation or experimental result was generated.",
        "END SITE_MOBILITY_REPORT",
    ])
    return site_rows,pair_rows,summary_rows,"\n".join(text_lines)+"\n"


def main():
    p=argparse.ArgumentParser(description="SHA-verified seed-to-seed Na site mobility audit")
    p.add_argument("--root",type=Path,default=Path.home()/"Projects"/"Mahdi")
    p.add_argument("--out",type=Path,default=Path.home()/"Desktop"/"NASICON_F2_F3_SITE_MOBILITY")
    args=p.parse_args()
    root=args.root.expanduser().resolve()
    out=args.out.expanduser().resolve()
    if not root.exists():
        p.error("Missing --root path: "+str(root))
    out.mkdir(parents=True,exist_ok=True)
    mod=import_deep(Path(__file__).resolve().parent/"NASICON_F2_F3_deep_traj_analysis.py")
    recs={}
    errors=[]
    with tempfile.TemporaryDirectory(dir=out,prefix="sha_verified_") as tempdir:
        accepted,where,warns=mod.discover(root,out,tempdir)
        if len(accepted)!=6:
            raise RuntimeError(f"Found {len(accepted)}/6 SHA-matched trajectories; no partial publication claims. "
                               +"; ".join(warns))
        expected={('F2','20260810'):0.00912,('F2','20260811'):0.00012,
                  ('F2','20260812'):0.00010,('F3','20260810'):0.00184,
                  ('F3','20260811'):0.01172,('F3','20260812'):0.01808}
        for cand in CANDIDATES:
            for seed in SEEDS:
                print(f"Analyzing {cand} {seed} (read-only, 4/8/12 ps)",flush=True)
                rec=summary_one(mod,accepted[(cand,seed)],cand,seed)
                recs[(cand,seed)]=rec
                observed=rec['results'][8]['global_p8']
                delta=abs(observed-expected[(cand,seed)])
                if delta>0.00015:
                    errors.append(f"{cand} {seed} old P>8A control differs by {delta:.6g}")
    if errors:
        raise RuntimeError("One or more previous-controls failed: "+"; ".join(errors))
    site,pairs,summary,report=do_science(recs,errors)
    csv_write(out/"per_na_site_mobility.csv",site)
    csv_write(out/"cross_seed_rank_and_overlap.csv",pairs)
    csv_write(out/"spatial_and_seed_summary.csv",summary)
    path=out/"NASICON_SITE_MOBILITY_EXPERT_SUMMARY.txt"
    path.write_text(report,encoding="utf8")
    print("\n"+report)
    print("Small report:",path)
    print("CSV results:",out)


if __name__=="__main__":
    main()
