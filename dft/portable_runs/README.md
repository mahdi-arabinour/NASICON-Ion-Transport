# Generated QE working directory

This directory contains no committed calculation runs. From the repository
root use `python3 dft/run_portable_dft.py prepare F1` (or F2/F3/F4/F5) to create
`F1/F1_vc_relax.in` from the corresponding path-normalized input under
`dft/qe_evidence/`, changing only `outdir` and `pseudo_dir` to relative paths.
`prepare` does not run Quantum ESPRESSO. `verify-pseudos` checks the included,
source-identical UPF files against their catalog MD5 digests. F4 is a known nonconverged calculation.
