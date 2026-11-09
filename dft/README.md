# Quantum ESPRESSO calculations

The scientific record is organized around the retained QE outputs and path-normalized inputs in
`qe_evidence/`, rather than input files reconstructed from incomplete calculation records.
`calculation_manifest.csv` links each of the five finalists to the selected
starting-structure file, QE input, archived output, current file SHA-256,
and accepted structure where available.

Run `python3 dft/run_portable_dft.py validate` to inspect all five source inputs
against the retained SSSP pseudopotential metadata. Run `prepare F1` (or another
finalist) to generate a temporary QE input under `dft/portable_runs/F1/` with only
`outdir` and `pseudo_dir` converted to repository-relative values. Prepared inputs
are generated from the available path-normalized input records; no duplicate
portable templates or old generator scripts are maintained.

F1, F2, F3 and F5 have accepted BFGS-relaxed QE geometries. F4 did not
converge, and `JOB DONE.` by itself is **not** proof of geometry convergence.
F2's final calculation starts from a documented intermediate damped geometry;
retain `qe_evidence/F2/preconditioning/`. The F3 Gamma and 2x2x2 fixed-geometry
SCF comparison remains under `qe_evidence/F3_kpoint/` (the 2x2x2 job failed
after its electronic step). F4's failed and rescue logs remain to support the
nonconvergence outcome.

The ten original UPF binaries are included under `frozen_inputs/pseudopotentials/`. Their identities are documented by
`frozen_inputs/pseudopotentials/SSSP_1.3.0_PBE_efficiency.json` and project
checksum records; `python3 dft/run_portable_dft.py verify-pseudos` validates those exact source files against the SSSP catalog MD5 digests.
The `.in` records use portable working-directory settings. Their upstream
input hashes are retained in `calculation_manifest.csv` and `qe_evidence/FILE_PROVENANCE.tsv`.
The original QE `.out` and `.xml` files remain unchanged.
No Quantum ESPRESSO job is run by the `validate` or `prepare` actions.
