# Raw-frame verification of 45 CHGNet-MD trajectories

**Completed 22 October 2026.** The authors executed the raw ASE trajectory replay against all six previously recovered and SHA-256-verified archives in the `nasicon-md-replay` environment on their Mac. This repository now contains the resulting numerical evidence and an additional cross-check script. No molecular-dynamics or DFT calculations were rerun.

## Provenance and verification scope

- Inputs: the original August archive with 21 trajectory members (15 used here) and five October archives containing 30 replicate trajectories. The August F2 800 K input was the original pilot archive member; it was not omitted. `seed20260811` and `seed20260812` are October replicate identifiers, **not** their actual execution dates.
- On the Mac, the replay validated SHA-256 digests for six archives and all 45 selected member files, then reconstructed trajectory-level sodium MSD, five lag-window fits, 4–14 ps diffusivity, framework drift, frame temperatures, and all 15 per-seed Arrhenius fits. Each trajectory has 1,251 stored frames at 0.02 ps intervals, covering 5 ps equilibration and 20 ps production.
- The authors uploaded the numerical replay outputs in `NASICON_45_RAW_TRAJ_RESULTS_VERIFIED.zip` (source ZIP SHA-256: `bfd67d8d13aa9ee34443f253d0f1fa98d1d478cef5bcf3b51df59a5773ece386`). The original six large binary archives **are not bundled in this repository**; reproducing the frame decoding independently requires obtaining those separately retained archives.
- The repository-side `validate_uploaded_replay.py` independently cross-checks the 45 keyed conditions, recorded member SHA-256 values against frozen reference manifests, all 45 recomputed diffusivities, all primary TAMSD slopes, 225 fit-window regressions, archived August TAMSD traces, and 15 Arrhenius fits. It **does not** claim to reread the original `.traj` binaries within this environment.

## Results

The original Mac replay reported **45/45** diffusivities within 1% of retained calculations (all within ~`1.2 x 10^-15` relative floating-point agreement), **45/45** matching preliminary sampling labels, and **15/15** reconstructed August time-origin-averaged MSD traces matching their saved reference CSV files. The repository-side cross-check also passes for the entire five-finalist by three-temperature by three-seed matrix.

At 800 K, independently processed three-seed mean sodium tracer diffusivities and sample-standard-deviation CVs are:

| Finalist | D800 (cm2/s) | CV across three seeds | Seed-level Arrhenius fits passing | DFT relaxation |
|---|---:|---:|---:|---|
| F1 | 1.35954e-05 | 23.8% | 1/3 | Accepted |
| F2 | 1.20217e-05 | 41.2% | 1/3 | Accepted |
| F3 | 1.42604e-05 | 23.7% | 1/3 | Accepted |
| F4 | 1.27911e-05 | 3.7% | 3/3 | Not converged |
| F5 | 1.25311e-05 | 25.4% | 1/3 | Accepted |

Seven of the fifteen per-seed three-temperature Arrhenius fits satisfy the retained **positive Ea and R2 >= 0.90** acceptance rule; four seed series have a nonmonotonic three-temperature diffusivity trend. A preliminary run-level label does not imply a reportable three-temperature activation-energy fit.

The five 800 K finalist means are close compared with the seed-to-seed variability. Although F3 has the largest observed mean, these data **do not** establish a statistically or physically stable conductivity ranking. The apparent Arrhenius fits use only three temperatures and cannot be treated as validated 300 K conductivity or first-principles migration barriers. In particular, F4's per-seed Arrhenius acceptance cannot substitute for its unconverged QE structural calculation.

## Limitations

1. Replaying archived trajectory frames verifies numerical provenance and implementation, not long-time, size, model-potential, or force-field convergence. The production windows remain 20 ps.
2. MSD lag times share correlated time origins; per-regression R2 and residuals do not provide independent uncertainty intervals on a material property.
3. Tracer Na diffusion is not an experimental conductivity; extrapolation to operating temperature remains unsupported here.
4. CHGNet dynamics, selected-force QE spot checks, and converged QE geometry are distinct evidence types; none independently proves convex-hull phase stability or electrochemical viability.
5. The original large `.traj` archives remain external. Their recorded SHA-256 digests, exact member names and 139 derived output files are traceable, but a journal data-deposit accession is not claimed.

## Verify this analysis without rerunning the MD

From the repository root:

```bash
python3 analysis_20261022/raw_frame_verified_20261022/validate_uploaded_replay.py \
  --repo . \
  --data analysis_20261022/raw_frame_verified_20261022/outputs \
  --output analysis_20261022/raw_frame_verified_20261022/REPLAY_CROSSCHECK_STATUS.json
cd analysis_20261022/raw_frame_verified_20261022
sha256sum -c REPLAY_OUTPUT_SHA256SUMS.txt
```

The complete replay output is in `outputs/`: 45 TAMSD traces, 45 diffusion-window tables, 45 frame-level timeseries, and four run/manifest/Arrhenius status files. Summary at `REPLAY_CROSSCHECK_STATUS.json`; supporting graphic at `FIG_S31_RAW_FRAME_D800_SEED_VARIABILITY.png`. The raw data in `outputs/` must remain unchanged.
