#!/usr/bin/env python3
"""NASICON F2/F3: fixed-framework and rare-event controls on SIX frozen 800 K trajectories.

Read-only analysis. NO CHGNet, QE/DFT, MD propagation, or retraining.
Requires NASICON_F2_F3_deep_traj_analysis.py in the same directory, plus numpy/ase.
Original raw trajectories are matched against the exact SHA-256 frozen ledger.

Usage (in activated nasicon-md-replay environment):
    python ~/Downloads/NASICON_F2_F3_geometry_and_rare_events.py --root ~/Projects/Mahdi

Writes small CSV and TXT summaries only (no trajectory frames, no huge ZIP).
"""

import argparse
import csv
import importlib.util
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CANDS = ("F2", "F3")
SEEDS = ("20260810", "20260811", "20260812")
LAGS = (4.0, 8.0, 12.0)
CUTS = (3.85, 3.95, 4.05)
THRESHOLDS = (4.0, 6.0, 8.0)
MIN_MATCH_EVENTS = 20


def load_deep(script_path):
    if not script_path.is_file():
        raise FileNotFoundError("Missing first analysis script: " + str(script_path))
    spec = importlib.util.spec_from_file_location("nasicon_frozen_deep", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if tuple(mod.LAGS_PS) != LAGS or tuple(mod.CUTOFFS_A) != CUTS:
        raise RuntimeError("Frozen analysis lags/cutoffs unexpectedly changed")
    return mod


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError("Required previous summary not found: " + str(path))
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to save empty results: " + str(path))
    cols = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=cols)
        out.writeheader()
        out.writerows(rows)


def mic_distance_squared(left, right, cell, inv_cell):
    """Fractional wrapping with the original fixed cell, matching frozen preprocessing."""
    df = (right - left) @ inv_cell
    df -= np.round(df)
    dr = df @ cell
    return np.einsum("ij,ij->i", dr, dr)


def analyze_one(mod, path, candidate, seed):
    frames = mod.read_trajectory(path, candidate)
    pos_unwrapped, cell_delta, cell, inv_cell = mod.unwrap_positions(frames)
    if cell_delta > 1e-5:
        raise ValueError(f"Cell was not constant in {candidate}/{seed}: {cell_delta}")
    corrected, symbols, drift = mod.remove_framework_drift(pos_unwrapped, frames)
    na_idx = np.where(symbols == "Na")[0]
    oxygen_idx = np.where(symbols == "O")[0]
    nNa = len(na_idx)
    prod = corrected[mod.PROD_START:]
    na_pos = prod[:, na_idx, :]
    masks = mod.neighbor_masks(frames, na_idx, oxygen_idx, cell, inv_cell)
    nprod = len(na_pos)
    edges = np.asarray(mod.BIN_EDGES_A, dtype=float)
    nb = len(edges) - 1
    geometry = []
    binned = {}
    rare = []
    windows = []
    backtracking = []

    for lag_ps in LAGS:
        lag = int(round(lag_ps / mod.FRAME_DT_PS))
        if lag <= 0 or lag >= nprod:
            raise ValueError("Lag outside 20 ps production")
        n_origins = nprod - lag
        vec = na_pos[lag:] - na_pos[:-lag]
        radius = np.linalg.norm(vec, axis=2)
        bins = np.searchsorted(edges, radius, side="right") - 1
        if np.any((bins < 0) | (bins >= nb)):
            raise ValueError("Na displacement outside frozen bin range")
        # These are overlapping origins; the following counts are NOT independent samples.
        for threshold in THRESHOLDS:
            hits = radius > threshold
            per_ion = np.sum(hits, axis=0)
            total = int(np.sum(per_ion))
            top5 = int(np.sum(np.sort(per_ion)[-min(5, nNa):]))
            active = int(np.sum(per_ion > 0))
            n_eff = float(total * total / np.sum(per_ion.astype(float)**2)) if total else 0.0
            busy_origin = np.sort(np.sum(hits, axis=1))
            k = max(1, int(math.ceil(n_origins * 0.10)))
            top10_origin_share = float(np.sum(busy_origin[-k:]) / total) if total else math.nan
            rare.append(dict(candidate=candidate, seed=seed, lag_ps=lag_ps,
                             threshold_A=threshold, total_event_count=total,
                             total_possible_events=int(hits.size), event_fraction=float(np.mean(hits)),
                             unique_Na_with_event=active, total_Na=nNa,
                             fraction_Na_with_event=active/nNa, top5_Na_event_share=top5/total if total else math.nan,
                             effective_Na_event_participation=n_eff,
                             top10pct_origin_event_share=top10_origin_share))
        # Independent TIME windows only, not independent ions/configurations.
        starts = np.arange(0, n_origins, lag, dtype=int)
        nonoverlap = radius[starts].ravel()
        r2 = nonoverlap**2
        mean2 = float(np.mean(r2))
        a2 = (3*np.mean(r2**2)/(5*mean2**2) - 1) if mean2 > 0 else math.nan
        windows.append(dict(candidate=candidate, seed=seed, lag_ps=lag_ps,
                            nonoverlap_origin_count=len(starts),
                            Na_displacements_sampled=len(nonoverlap),
                            alpha2_nonoverlap=float(a2),
                            p_gt4_nonoverlap=float(np.mean(nonoverlap > 4)),
                            p_gt6_nonoverlap=float(np.mean(nonoverlap > 6)),
                            p_gt8_nonoverlap=float(np.mean(nonoverlap > 8))))

        # Reversibility: two consecutive disjoint lag-length segments per Na.
        # This is exploratory; for 12 ps no two such segments fit in 20 ps.
        starts2 = np.arange(0, nprod - 2*lag, lag, dtype=int)
        if len(starts2):
            v1 = na_pos[starts2 + lag] - na_pos[starts2]
            v2 = na_pos[starts2 + 2*lag] - na_pos[starts2 + lag]
            a = np.linalg.norm(v1, axis=2)
            b = np.linalg.norm(v2, axis=2)
            eligible = (a > 4.0) & (b > 0.1)
            dot = np.einsum("ijk,ijk->ij", v1, v2)
            cosine = np.divide(dot, a*b, out=np.full(a.shape, np.nan), where=(a*b > 1e-10))
            n = int(np.sum(eligible))
            retrace = int(np.sum((cosine < -0.5) & eligible))
            net = np.linalg.norm(v1 + v2, axis=2)
            strong_return = int(np.sum((net < a/2.0) & eligible))
            backtracking.append(dict(candidate=candidate, seed=seed, lag_ps=lag_ps,
                                     consecutive_window_pairs=len(starts2),
                                     qualifying_first_steps_gt4A=n,
                                     backtracking_cos_lt_neg05_count=retrace,
                                     backtracking_fraction=retrace/n if n else math.nan,
                                     half_displacement_return_count=strong_return,
                                     half_displacement_return_fraction=strong_return/n if n else math.nan))

        # Each origin uses the SAME Na(t0), Na(t1), O(t0), O(t1).
        #   observed: N(t1)-O(t1)
        #   Na-only:  N(t1)-O(t0)  [oxygen frozen at each origin]
        #   O-only:   N(t0)-O(t1)  [Na frozen at each origin]
        # All positions are in the same framework-drift-corrected coordinate system.
        # Keep per-Na event counts to match the original average-of-retention calculation.
        cache = {cut: {"actual": np.empty((n_origins, nNa), dtype=float),
                       "na_only": np.empty((n_origins, nNa), dtype=float),
                       "o_only": np.empty((n_origins, nNa), dtype=float),
                       "gain": np.empty((n_origins, nNa), dtype=float),
                       "loss": np.empty((n_origins, nNa), dtype=float)} for cut in CUTS}
        for t0 in range(n_origins):
            t1 = t0 + lag
            # Only distance-check oxygen atoms initially within the LARGEST cutoff.
            # This reduces ~16,000 pairs per origin to ~800, with exact inclusion.
            ni, oi = np.nonzero(masks[CUTS[-1]][t0])
            na0 = prod[t0, na_idx[ni], :]
            na1 = prod[t1, na_idx[ni], :]
            o0 = prod[t0, oxygen_idx[oi], :]
            o1 = prod[t1, oxygen_idx[oi], :]
            d2_naonly = mic_distance_squared(na1, o0, cell, inv_cell)
            d2_oonly = mic_distance_squared(na0, o1, cell, inv_cell)
            for cut in CUTS:
                present0 = masks[cut][t0, ni, oi]
                present1 = masks[cut][t1, ni, oi]
                naonly = d2_naonly < cut**2
                oonly = d2_oonly < cut**2
                initial = np.bincount(ni, weights=present0, minlength=nNa)
                observed = np.bincount(ni, weights=(present0 & present1), minlength=nNa)
                fixedo = np.bincount(ni, weights=(present0 & naonly), minlength=nNa)
                fixedna = np.bincount(ni, weights=(present0 & oonly), minlength=nNa)
                # Net observed-minus-fixed oxygen, with gains/losses separated.
                gain = np.bincount(ni, weights=(present0 & present1 & ~naonly), minlength=nNa)
                loss = np.bincount(ni, weights=(present0 & ~present1 & naonly), minlength=nNa)
                if np.any(initial <= 0):
                    raise ValueError(f"Unexpected empty initial shell in {candidate} {seed} at cutoff {cut}")
                c = cache[cut]
                c["actual"][t0] = observed/initial
                c["na_only"][t0] = fixedo/initial
                c["o_only"][t0] = fixedna/initial
                c["gain"][t0] = gain/initial
                c["loss"][t0] = loss/initial

        for cut in CUTS:
            c = cache[cut]
            residual = c["actual"] - c["na_only"]
            if not np.allclose(residual, c["gain"] - c["loss"], rtol=0, atol=1e-12):
                raise ValueError(f"Geometric gain/loss conservation failed for {candidate} {seed} {lag_ps} {cut}")
            geometry.append(dict(candidate=candidate, seed=seed, lag_ps=lag_ps, cutoff_A=cut,
                n_origins=n_origins, n_Na=nNa,
                avg_actual_retention=float(np.mean(c["actual"])),
                avg_oxygen_frozen_retention=float(np.mean(c["na_only"])),
                avg_Na_frozen_retention=float(np.mean(c["o_only"])),
                oxygen_motion_net_delta_actual_minus_frozen=float(np.mean(residual)),
                mean_abs_event_difference_actual_vs_frozen=float(np.mean(np.abs(residual))),
                fraction_events_changed_by_oxygen_motion=float(np.mean(np.abs(residual) > 1e-12)),
                oxygen_motion_neighbor_gain_fraction=float(np.mean(c["gain"])),
                oxygen_motion_neighbor_loss_fraction=float(np.mean(c["loss"])),
                p_gt4=float(np.mean(radius > 4)),
                p_gt6=float(np.mean(radius > 6)),
                p_gt8=float(np.mean(radius > 8))))
            bidx = bins.ravel()
            fields = {}
            for name in ("actual", "na_only", "o_only"):
                vals = c[name].ravel()
                fields[name] = np.bincount(bidx, weights=vals, minlength=nb)
            count = np.bincount(bidx, minlength=nb)
            binned[(candidate, seed, lag_ps, cut)] = dict(count=count, **fields)
        print(f"Completed {candidate} {seed}: {lag_ps:g} ps (all 3 cutoffs)", flush=True)
    return geometry, binned, rare, windows, backtracking


def matched_summaries(binned, mod):
    """Same predeclared shared-support bin scheme as the frozen first analysis."""
    rows = []
    for which, seeds in (("original_two", SEEDS[1:]), ("all_three", SEEDS)):
        for lag in LAGS:
            for cut in CUTS:
                by_c = {}
                for cand in CANDS:
                    arr = [binned[(cand,s,lag,cut)] for s in seeds]
                    counts = np.stack([x["count"] for x in arr])
                    sums = {col: np.sum([x[col] for x in arr], axis=0) for col in ("actual", "na_only", "o_only")}
                    by_c[cand] = (counts, np.sum(counts,axis=0), sums)
                ca, na, sa = by_c["F2"]
                cb, nb, sb = by_c["F3"]
                eligible = (np.all(ca >= MIN_MATCH_EVENTS,axis=0) &
                            np.all(cb >= MIN_MATCH_EVENTS,axis=0))
                if not np.any(eligible):
                    raise ValueError("No shared bins for " + str((which,lag,cut)))
                p2 = na/np.sum(na)
                p3 = nb/np.sum(nb)
                w = 0.5*(p2+p3)
                w[~eligible]=0.0
                w /= np.sum(w)
                z = dict(seed_set=which,lag_ps=lag,cutoff_A=cut,
                    shared_bin_count=int(np.sum(eligible)),
                    f2_covered_fraction=float(np.sum(p2[eligible])),
                    f3_covered_fraction=float(np.sum(p3[eligible])))
                for cand, total, sums in (("f2", na, sa),("f3",nb,sb)):
                    for metric in ("actual", "na_only", "o_only"):
                        v=sums[metric]
                        z[cand+"_raw_"+metric] = float(np.sum(v)/np.sum(total))
                        means=np.divide(v,total,out=np.zeros_like(v),where=total>0)
                        z[cand+"_matched_"+metric] = float(np.dot(w,means))
                for mode in ("raw", "matched"):
                    for metric in ("actual", "na_only", "o_only"):
                        z["f3_minus_f2_"+mode+"_"+metric]=z["f3_"+mode+"_"+metric]-z["f2_"+mode+"_"+metric]
                    z["f3_minus_f2_"+mode+"_oxygen_excess"] = (
                        z["f3_minus_f2_"+mode+"_actual"]-z["f3_minus_f2_"+mode+"_na_only"])
                rows.append(z)
    return rows


def check_baseline(mod, geom, matched, result_dir):
    old_rows = read_csv(result_dir/"per_seed_metrics.csv")
    reference = {(r["candidate"],r["seed"],float(r["lag_ps"]),float(r["cutoff_A"])):r for r in old_rows}
    errors = []
    max_abs = 0.0
    for x in geom:
        key=(x["candidate"],x["seed"],x["lag_ps"],x["cutoff_A"])
        if key not in reference:
            errors.append("Missing previous per_seed_metrics row: "+str(key))
            continue
        orig=reference[key]
        for key_new,key_old in (("avg_actual_retention","mean_initial_O_retention"),
                                ("p_gt4","p_r_gt_4A"),
                                ("p_gt6","p_r_gt_6A"),
                                ("p_gt8","p_r_gt_8A")):
            diff=abs(float(x[key_new])-float(orig[key_old]))
            max_abs=max(max_abs,diff)
            if diff > 1e-10:
                errors.append(f"Baseline mismatch {key}: {key_new} diff={diff:.6g}")
    old_matched=read_csv(result_dir/"matched_displacement_comparisons.csv")
    old_m={(r["seed_set"],float(r["lag_ps"]),float(r["cutoff_A"])):r for r in old_matched}
    max_matched_error=0.0
    for x in matched:
        key=(x["seed_set"],x["lag_ps"],x["cutoff_A"])
        if key not in old_m:
            errors.append("Missing previous matched row: "+str(key))
            continue
        for new,old in (("f2_matched_actual","displacement_matched_f2_retention"),
                        ("f3_matched_actual","displacement_matched_f3_retention"),
                        ("f3_minus_f2_matched_actual","displacement_matched_delta_f3_minus_f2")):
            diff=abs(float(x[new])-float(old_m[key][old]))
            max_matched_error=max(max_matched_error,diff)
            if diff > 1e-10:
                errors.append(f"Matched baseline mismatch {key}: {new} diff={diff:.6g}")
    return dict(baseline_pass=not errors, max_original_metric_difference=max_abs,
                max_original_matched_difference=max_matched_error, errors=errors)


def fmt(x, n=4):
    try:
        f=float(x)
        if not math.isfinite(f):
            return "NA"
        return f"{f:.{n}f}"
    except (ValueError,TypeError):
        return "NA"


def make_report(geom, matched, rare, windows, back, qa, locations):
    lines=["NASICON F2/F3: geometric oxygen-control and rare-event analysis",
           "Existing six archived 800 K, 20 ps production trajectories ONLY; no new MD/DFT.",
           f"SHA-verified: {len(locations)}/6; baseline controls: {'PASS' if qa['baseline_pass'] else 'FAIL'}",
           "",
           "A. Actual versus frozen-oxygen/Na contacts (8 ps, 3.95 A cutoff)",
           "model seed      actual    O_frozen  Na_frozen  actual-minus-O_frozen  mean_abs_event_delta  gains   losses"]
    for cand in CANDS:
        for seed in SEEDS:
            x=next(r for r in geom if r["candidate"]==cand and r["seed"]==seed and r["lag_ps"]==8 and r["cutoff_A"]==3.95)
            lines.append(f"{cand:<5} {seed}  {fmt(x['avg_actual_retention']):>7} {fmt(x['avg_oxygen_frozen_retention']):>10} "
                         f"{fmt(x['avg_Na_frozen_retention']):>10} {fmt(x['oxygen_motion_net_delta_actual_minus_frozen']):>20} "
                         f"{fmt(x['mean_abs_event_difference_actual_vs_frozen']):>21} "
                         f"{fmt(x['oxygen_motion_neighbor_gain_fraction']):>6} {fmt(x['oxygen_motion_neighbor_loss_fraction']):>7}")
    lines += ["", "B. Full three-seed F3-F2 contrasts at matched Na displacement", 
              "lag cutoff   raw_actual  matched_actual  matched_O_frozen  matched_oxygen_excess  shared_support_F2/F3"]
    for lag in LAGS:
        for cut in CUTS:
            x=next(r for r in matched if r["seed_set"]=="all_three" and r["lag_ps"]==lag and r["cutoff_A"]==cut)
            lines.append(f"{lag:>3.0f} {cut:>5.2f} {fmt(x['f3_minus_f2_raw_actual'],5):>12} "
                         f"{fmt(x['f3_minus_f2_matched_actual'],5):>14} "
                         f"{fmt(x['f3_minus_f2_matched_na_only'],5):>17} "
                         f"{fmt(x['f3_minus_f2_matched_oxygen_excess'],5):>21} "
                         f"{fmt(x['f2_covered_fraction'],3)}/{fmt(x['f3_covered_fraction'],3)}")
    lines += ["", "C. Per-seed rare displacement participation (8 ps; >8 A)",
              "model seed     event%  Na_with_events/total  top5_Na_share  effective_participating_Na  top10pct_origins_share"]
    for cand in CANDS:
        for seed in SEEDS:
            x=next(r for r in rare if r["candidate"]==cand and r["seed"]==seed and r["lag_ps"]==8 and r["threshold_A"]==8)
            lines.append(f"{cand:<5} {seed} {fmt(100*x['event_fraction'],3):>7} "
                         f"{x['unique_Na_with_event']:>7}/{x['total_Na']:<3} "
                         f"{fmt(x['top5_Na_event_share'],3):>13} "
                         f"{fmt(x['effective_Na_event_participation'],2):>25} "
                         f"{fmt(x['top10pct_origin_event_share'],3):>22}")
    lines += ["", "D. Nonoverlapping 8-ps start windows (two windows/Na/seed)",
              "model seed     P(>6A)  P(>8A)  alpha2  windows"]
    for cand in CANDS:
        for seed in SEEDS:
            x=next(r for r in windows if r['candidate']==cand and r['seed']==seed and r['lag_ps']==8)
            lines.append(f"{cand:<5} {seed} {fmt(x['p_gt6_nonoverlap'],4):>8} {fmt(x['p_gt8_nonoverlap'],4):>8} "
                         f"{fmt(x['alpha2_nonoverlap'],3):>7} {x['nonoverlap_origin_count']:>8}")
    lines += ["", "E. Exploratory consecutive-window backtracking (4 ps windows, first step >4 A)",
              "model seed      n  cos<-0.5_fraction  return_to_half_fraction"]
    for cand in CANDS:
        for seed in SEEDS:
            x=next(r for r in back if r['candidate']==cand and r['seed']==seed and r['lag_ps']==4)
            lines.append(f"{cand:<5} {seed} {x['qualifying_first_steps_gt4A']:>6} "
                         f"{fmt(x['backtracking_fraction'],3):>17} {fmt(x['half_displacement_return_fraction'],3):>24}")
    lines += ["", "CRITICAL INTERPRETATION:",
              "- Original-neighbor retention is cutoff/geometry dependent. Controls freeze oxygen at EACH t0,",
              "  or freeze Na at EACH t0, after removing common framework translation.",
              "- A near-zero difference in mean retention does NOT prove oxygen is immobile; check",
              "  gain/loss and mean-absolute differences for cancellation.",
              "- The O-frozen / Na-frozen controls are geometric counterfactuals, NOT isolated causal mechanisms.",
              "- Three velocity seeds share one occupational configuration per composition.",
              "- Na ions, overlapping time origins and many lag windows are statistically correlated.",
              "- Two nonoverlap 8-ps windows are too few for a formal independent-sample inference.",
              "- F2 and F3 change Na, Si/P, and dopant identity simultaneously; no dopant-only cause.",
              "- NO predicted 25 C conductivity, validated hopping barrier, phase stability or synthesis claim.",
              "- Treat any result as descriptive until physical and statistical checks are reviewed.",
              "END NASICON_GEOMETRY_REPORT"]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description="Read-only geometric controls for existing NASICON F2/F3 MD")
    p.add_argument("--root",type=Path,default=Path.home()/"Projects"/"Mahdi")
    p.add_argument("--previous",type=Path,default=Path.home()/"Desktop"/"NASICON_F2_F3_DEEP_RESULTS")
    p.add_argument("--out",type=Path,default=Path.home()/"Desktop"/"NASICON_F2_F3_GEOMETRY_RESULTS")
    p.add_argument("--deep-script",type=Path,default=Path(__file__).with_name("NASICON_F2_F3_deep_traj_analysis.py"))
    args=p.parse_args()
    root=args.root.expanduser().resolve()
    previous=args.previous.expanduser().resolve()
    out=args.out.expanduser().resolve()
    if not root.is_dir():
        p.error("--root not found: "+str(root))
    if not (previous/"run_report.json").is_file():
        p.error("The earlier analysis results are missing: "+str(previous))
    prior=json.loads((previous/"run_report.json").read_text(encoding="utf-8"))
    if prior.get("total_verified_and_analyzed")!=6 or not prior.get("baseline_checks_pass"):
        p.error("Previous six-trajectory QA is incomplete; STOP")
    mod=load_deep(args.deep_script.expanduser().resolve())
    out.mkdir(parents=True,exist_ok=True)
    all_geom=[]
    all_bins={}
    all_rare=[]
    all_windows=[]
    all_back=[]
    locations={}
    with tempfile.TemporaryDirectory(prefix="nasicon_geometry_verified_") as tmp:
        available, locations, rejected=mod.discover(root, out, tmp)
        if rejected:
            print("Discovery warnings:",rejected,flush=True)
        missing=[(c,s) for c in CANDS for s in SEEDS if (c,s) not in available]
        if missing:
            raise RuntimeError("STOP: missing SHA-matched trajectory: "+str(missing))
        for cand in CANDS:
            for seed in SEEDS:
                print(f"Analyzing {cand} {seed} at 800 K (read-only)",flush=True)
                g,b,r,w,bt=analyze_one(mod,available[(cand,seed)],cand,seed)
                all_geom.extend(g)
                all_bins.update(b)
                all_rare.extend(r)
                all_windows.extend(w)
                all_back.extend(bt)
    matched=matched_summaries(all_bins,mod)
    qa=check_baseline(mod,all_geom,matched,previous)
    qa.update(dict(verified_six_sha256=True,run_utc=datetime.now(timezone.utc).isoformat(),
                   summary_script_version="geometry_v1_20261026",
                   source_sha256={f"{c}_{s}":next(x["sha256"] for x in mod.LEDGER if x['candidate']==c and x['seed']==s)
                                  for c in CANDS for s in SEEDS},
                   original_locations={f"{c}_{s}":locations[(c,s)] for c in CANDS for s in SEEDS}))
    if not qa["baseline_pass"]:
        (out/"QA_STOP.json").write_text(json.dumps(qa,indent=2),encoding="utf-8")
        raise RuntimeError("STOP: new script did not reproduce old metrics. Details: "+str(out/"QA_STOP.json"))
    write_csv(out/"geometric_controls_per_seed.csv",all_geom)
    write_csv(out/"displacement_matched_geometric_controls.csv",matched)
    write_csv(out/"rare_event_concentration.csv",all_rare)
    write_csv(out/"nonoverlapping_windows.csv",all_windows)
    write_csv(out/"exploratory_backtracking.csv",all_back)
    (out/"QA.json").write_text(json.dumps(qa,indent=2),encoding="utf-8")
    report=make_report(all_geom,matched,all_rare,all_windows,all_back,qa,locations)
    (out/"NASICON_GEOMETRY_EXPERT_SUMMARY.txt").write_text(report,encoding="utf-8")
    print("\n"+report,flush=True)
    print("REPORT:",out/"NASICON_GEOMETRY_EXPERT_SUMMARY.txt")
    print("CSV RESULTS:",out)
    print("All six SHA-256 verified; earlier per-seed and displacement-matched controls: PASS")


if __name__=="__main__":
    try:
        main()
    except (ImportError,FileNotFoundError,ValueError,RuntimeError) as e:
        print("ERROR:",e,file=sys.stderr)
        sys.exit(2)
