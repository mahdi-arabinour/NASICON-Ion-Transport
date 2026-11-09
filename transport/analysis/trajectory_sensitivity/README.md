# NASICON CHGNet-MD postprocessing evidence package

This contains (1) completed extended numerical analyses from the 45 *retained processed run summaries* and the 15 August Na MSD CSV traces, and (2) a read-only ASE raw-frame analyzer prepared for the original six already-recovered archives. No CHGNet dynamics or DFT is run.

## Completed now

See `EXPERT_MD_REANALYSIS_REPORT_20261022.md`, `derived/` and `extend_md_evidence.py`.

- The 45-run matrix contains all 5 x 3 x 3 runs.
- All 45 individual run-level diffusion-screening flags pass.
- Seven of 15 seed-specific Arrhenius fits pass; four seed series are non-monotonic.
- Outputs include 800 K candidate overlap, temperature-by-temperature seed variability, 50,000-draw descriptive resampling, August alternate fit-window activation energy ranges.

## Run on the Mac containing the existing archives

The recovered archives are expected at these pre-existing paths:

- `$HOME/Projects/Mahdi/nasicon-chgnet-raw-md-20260810.tar.gz`
- `$HOME/Projects/Mahdi/NASICON_OCTOBER_MD_REPLICATES_20261022/NASICON_MD_F1_20261022.tar.gz` through `NASICON_MD_F5_20261022.tar.gz`

With `numpy`, `pandas` and `ase` installed in the current Python environment:

```bash
python3 reanalyze_45_raw_traj.py --archives-root "$HOME/Projects/Mahdi" --out "$HOME/Downloads/NASICON_45_RAW_TRAJ_RESULTS"
```

The script reads archived `.traj` files into temporary storage **one at a time** and does not modify the archives. It computes Na MSD after periodic unwrapping and non-Na framework drift removal, 4-14 ps fitted tracer diffusivity, five lag-window fits and CV, full time-series Na/framework MSD, structural and temperature consistency checks, and all seed-level Arrhenius fits. It flags any divergence from the retained 45-run summary and cross-checks the 15 original August reconstructed Na MSD traces directly against their preserved reference CSVs. SHA256 is validated for all six archives and 45 trajectory members by default.

No new MD is carried out. `seed20260811` and `seed20260812` identify October replicate seeds, not their execution dates.

## Tests and limitations

- `python3 -m unittest discover -s . -p 'test*.py' -v` — four tests for data-grid integrity, PBC unwrapping/framework drift, time-origin MSD and units.
- The real raw-frame replay has **not run in this workspace**, because the six `.tar.gz` trajectory archives were not included in the research-release tarball. Treat its output as pending verification, not a completed result.
- Three seeds per temperature and short 20 ps production cannot establish converged diffusivity, a physical conductivity ordering, or experimental transport.

The full six-archive traversal and output-writing path was exercised against a 45-member *synthetic* archive fixture with a test ASE-compatible reader, in addition to the four standalone numerical unit tests. This is software QA, **not** a scientific raw-frame result.
