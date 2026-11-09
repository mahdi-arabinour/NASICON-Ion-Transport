#!/usr/bin/env python3
"""Read-only F1/F2 cross-layer evidence extraction from frozen NASICON sources.

This analysis does not relax structures, run MD, or compute an ionic-conductivity model.
Requires gemmi, scipy, numpy (versions specified in repository requirements.txt).
Run: python3 transport/analysis/f1_f2_cross_layer/analyze.py [--verify]
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
from pathlib import Path
import statistics

import gemmi
import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

CASE = {
    "F1": {"dopant": "In", "id": "NASICON_C_610ACBF0099065DB"},
    "F2": {"dopant": "Ga", "id": "NASICON_C_93B191BDB2A419C1"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def csv_rows(relative_path: str) -> list[dict]:
    with (ROOT / relative_path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def shell_metrics(relative_path: str, dopant: str) -> dict[str, float]:
    s = gemmi.read_small_structure(str(ROOT / relative_path))
    center = [site for site in s.sites if site.element.name == dopant]
    oxygens = [site for site in s.sites if site.element.name == "O"]
    assert len(s.sites) == 409 and len(center) == 1 and len(oxygens) == 240, relative_path
    dop = center[0]
    nearest = sorted(
        ((s.cell.find_nearest_pbc_image(dop.fract, site.fract, 0).dist(), site)
         for site in oxygens),
        key=lambda rec: rec[0],
    )
    close = nearest[:6]
    lengths = [v for v, _ in close]
    mu = statistics.mean(lengths)
    # Baur's six-bond normalized deviation from the mean.
    baur = statistics.mean(abs(d - mu) / mu for d in lengths)
    # Each oxygen is mapped to its nearest periodic image before convex hull.
    dop_cart = s.cell.orthogonalize(dop.fract)
    vertices = []
    for _, oxygen in close:
        p = s.cell.find_nearest_pbc_position(dop_cart, s.cell.orthogonalize(oxygen.fract), 0)
        vertices.append([p.x, p.y, p.z])
    hull_volume = float(ConvexHull(np.asarray(vertices, dtype=float)).volume)
    return {"mean_O6_A": mu, "baur_index": baur, "O6_volume_A3": hull_volume,
            "oxygen_neighbors_within_2p65_A": sum(d <= 2.65 for d, _ in nearest),
            "sixth_nearest_O_A": nearest[5][0],
            "seventh_nearest_O_A": nearest[6][0]}


def mapped_sites(relative_path: str) -> tuple[tuple[float, ...], Counter]:
    s = gemmi.read_small_structure(str(ROOT / relative_path))
    p = s.cell.parameters
    cell = tuple(round(float(v), 7) for v in p)
    # Relabel only the sole In/Ga dopant. Every other site's identity and
    # position must match exactly at the archived precision.
    sites = Counter(
        (
            "D" if site.element.name in ("In", "Ga") else site.element.name,
            round(site.fract.x % 1, 6),
            round(site.fract.y % 1, 6),
            round(site.fract.z % 1, 6),
        )
        for site in s.sites
    )
    return cell, sites


def render_csv(rows: list[dict], cols: list[str]) -> str:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def f(v: float, digits: int = 9) -> str:
    return f"{v:.{digits}f}"


def run() -> dict[str, str]:
    archived = csv_rows("chgnet/static/results/relaxation_summary.csv")
    by_structure = {r["structure_id"]: r for r in archived}
    assert len(by_structure) == 100, "Frozen CHGNet record count changed"
    order_rows = []
    per_case: dict[str, list[dict[str, float]]] = {"F1": [], "F2": []}
    for j in range(1, 11):
        order_id = f"ORD{j:02d}"
        m = {}
        for finalist in ("F1", "F2"):
            cid = CASE[finalist]["id"]
            sid = f"{cid}_{order_id}"
            r = by_structure[sid]
            assert r["relax_status"] == "CONVERGED_QC_PASS", sid
            source = ROOT / r["input_cif"]
            relaxed = ROOT / r["relaxed_cif"]
            assert source.is_file() and relaxed.is_file()
            assert sha256(source) == r["input_sha256"], sid
            m[finalist] = {
                "source": r["input_cif"], "relaxed": r["relaxed_cif"],
                "source_sha": sha256(source), "relaxed_sha": sha256(relaxed),
                "values": shell_metrics(r["relaxed_cif"], CASE[finalist]["dopant"]),
            }
            per_case[finalist].append(m[finalist]["values"])
        c1, sites1 = mapped_sites(m["F1"]["source"])
        c2, sites2 = mapped_sites(m["F2"]["source"])
        assert c1 == c2 and sites1 == sites2, "Unmatched In/Ga initial ordering: " + order_id
        row = {"ordering": order_id, "identical_initial_sites_after_In_Ga_relabel": "YES"}
        for label, case in (("F1_In", "F1"), ("F2_Ga", "F2")):
            x = m[case]
            row.update({
                label + "_source_cif": x["source"],
                label + "_source_sha256": x["source_sha"],
                label + "_relaxed_cif": x["relaxed"],
                label + "_relaxed_sha256": x["relaxed_sha"],
                label + "_mean_O6_A": f(x["values"]["mean_O6_A"]),
                label + "_baur_index": f(x["values"]["baur_index"]),
                label + "_O6_volume_A3": f(x["values"]["O6_volume_A3"]),
                label + "_oxygen_neighbors_within_2p65_A": x["values"]["oxygen_neighbors_within_2p65_A"],
                label + "_sixth_nearest_O_A": f(x["values"]["sixth_nearest_O_A"]),
                label + "_seventh_nearest_O_A": f(x["values"]["seventh_nearest_O_A"]),
            })
        for key in ("mean_O6_A", "baur_index", "O6_volume_A3"):
            row["Ga_minus_In_" + key] = f(m["F2"]["values"][key] - m["F1"]["values"][key])
        order_rows.append(row)
    assert len(order_rows) == 10
    assert all(float(r["Ga_minus_In_mean_O6_A"]) < 0 for r in order_rows)
    assert all(float(r["Ga_minus_In_baur_index"]) > 0 for r in order_rows)
    assert all(float(r["Ga_minus_In_O6_volume_A3"]) < 0 for r in order_rows)
    assert [int(r["F2_Ga_oxygen_neighbors_within_2p65_A"]) for r in order_rows].count(5) == 3
    assert [int(r["F1_In_oxygen_neighbors_within_2p65_A"]) for r in order_rows].count(6) == 10

    md = csv_rows("transport/results/replicate_md_45_run_combined.csv")
    assert len(md) == 45
    archived_stats = csv_rows("transport/results/replicate_md_3seed_condition_stats.csv")
    md_rows = []
    summary_rows = []
    for fkey in ("F1", "F2"):
        meta = CASE[fkey]
        trials = sorted(
            (r for r in md if r["finalist"] == fkey and float(r["target_temperature_K"]) == 800.0),
            key=lambda r: int(r["seed"]),
        )
        assert [int(r["seed"]) for r in trials] == [20260810, 20260811, 20260812]
        assert all(r["ordering_id"] == "ORD04" for r in trials)
        ds = [float(r["D_Na_cm2_s"]) for r in trials]
        d_mean, d_sd = statistics.mean(ds), statistics.stdev(ds)
        d_cv = d_sd / d_mean
        previous = next(
            r for r in archived_stats
            if r["finalist"] == fkey and float(r["target_temperature_K"]) == 800.0
        )
        for key, value in (("D_mean_cm2_s", d_mean), ("D_sd_cm2_s", d_sd), ("D_between_seed_CV", d_cv)):
            assert abs(float(previous[key]) - value) <= 1e-13 * max(1., abs(value)), (fkey, key)
        for r in trials:
            seed = int(r["seed"])
            tpath = f"raw_md/trajectories/{fkey}/800K/seed_{seed}/md.traj"
            assert (ROOT / tpath).is_file(), tpath
            md_rows.append({
                "finalist": fkey, "dopant": meta["dopant"],
                "ordering": r["ordering_id"], "seed": seed,
                "D_800K_cm2_s": f(float(r["D_Na_cm2_s"]), 13),
                "D_fit_R2": f(float(r["D_fit_R2"])),
                "within_run_window_CV": f(float(r["D_window_CV"])),
                "source_class": r["source"], "raw_trajectory": tpath,
                "raw_trajectory_sha256": sha256(ROOT / tpath),
            })
        dq = {
            k: shell_metrics(
                f"validation/scientific_checks/structural_strengthening/authoritative_qe_cifs/{fkey}_QE_final_authoritative.cif",
                meta["dopant"],
            )[k]
            for k in ("mean_O6_A", "baur_index", "O6_volume_A3")
        }
        def agg(key: str, fn):
            return f(fn(v[key] for v in per_case[fkey]))
        summary_rows.append({
            "finalist": fkey, "dopant": meta["dopant"], "nominal_formula": trials[0]["formula"],
            "n_paired_CHGNet_orderings": 10,
            "CHGNet_mean_O6_A_median": agg("mean_O6_A", statistics.median),
            "CHGNet_mean_O6_A_min": agg("mean_O6_A", min),
            "CHGNet_mean_O6_A_max": agg("mean_O6_A", max),
            "CHGNet_baur_median": agg("baur_index", statistics.median),
            "CHGNet_baur_min": agg("baur_index", min),
            "CHGNet_baur_max": agg("baur_index", max),
            "CHGNet_O6_volume_A3_median": agg("O6_volume_A3", statistics.median),
            "CHGNet_O6_volume_A3_min": agg("O6_volume_A3", min),
            "CHGNet_O6_volume_A3_max": agg("O6_volume_A3", max),
            "CHGNet_n_five_O_within_2p65_A": sum(v["oxygen_neighbors_within_2p65_A"] == 5 for v in per_case[fkey]),
            "CHGNet_n_six_O_within_2p65_A": sum(v["oxygen_neighbors_within_2p65_A"] == 6 for v in per_case[fkey]),
            "QE_ORD04_mean_O6_A": f(dq["mean_O6_A"]),
            "QE_ORD04_baur": f(dq["baur_index"]),
            "QE_ORD04_O6_volume_A3": f(dq["O6_volume_A3"]),
            "D_800K_seed20260810_cm2_s": f(ds[0], 13),
            "D_800K_three_seed_mean_cm2_s": f(d_mean, 13),
            "D_800K_three_seed_sample_sd_cm2_s": f(d_sd, 13),
            "D_800K_three_seed_CV": f(d_cv, 9),
            "MD_simulated_occupation": "ORD04 only; three velocity seeds",
        })

    assert 0.016 < float(summary_rows[0]["QE_ORD04_baur"]) < 0.018
    assert 0.038 < float(summary_rows[1]["QE_ORD04_baur"]) < 0.040
    assert float(summary_rows[0]["D_800K_seed20260810_cm2_s"]) < float(summary_rows[1]["D_800K_seed20260810_cm2_s"])
    assert float(summary_rows[0]["D_800K_three_seed_mean_cm2_s"]) > float(summary_rows[1]["D_800K_three_seed_mean_cm2_s"])
    return {
        "paired_CHGNet_orderings.csv": render_csv(order_rows, list(order_rows[0])),
        "800K_MD_three_seeds.csv": render_csv(md_rows, list(md_rows[0])),
        "F1_F2_cross_layer_summary.csv": render_csv(summary_rows, list(summary_rows[0])),
    }


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--verify", action="store_true", help="Recalculate and compare with frozen CSVs (no writes)")
    args = a.parse_args()
    data = run()
    for name, value in data.items():
        path = OUT / name
        if args.verify:
            assert path.read_text(encoding="utf-8") == value, "Output differs: " + str(path)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(value, encoding="utf-8", newline="")
    print("PASS: 10 paired In/Ga starting geometries; 20 relaxed CIFs; 2 QE final CIFs; 6 original MD trajectories; 800 K three-seed summary", "VERIFY" if args.verify else "WRITTEN")


if __name__ == "__main__":
    main()
