# Quantum ESPRESSO source evidence

These are path-normalized Quantum ESPRESSO inputs and original outputs for the five finalists. The original QE output files have not been altered. The `.in` files have portable working-directory settings; their original input SHA-256 digests are retained separately in the provenance index. No new DFT calculation was performed. `FILE_PROVENANCE.tsv` records current-file SHA-256 values and, for normalized QE inputs, the upstream input SHA-256; omitted preliminary and non-final files remain omitted. The ten verified third-party pseudopotential files are included separately under `dft/frozen_inputs/pseudopotentials/`, subject to their original licenses.

## Interpreting the results

| Finalist | QE geometric relaxation | Authoritative evidence |
|---|---|---|
| F1 | Converged | `F1/vc_relax_converged.out` |
| F2 | Converged | `F2/final/F2_final_common_vc_relax_CORRECT.out` |
| F3 | Converged | `F3/vc_relax_converged.out` |
| F4 | **Not converged** | `F4/F4_FINAL_STATUS_20260814.txt`, FIRE preconditioning and failed final BFGS outputs |
| F5 | Converged | `F5/vc_relax_converged.out` |

F1, F2, F3 and F5 authoritative `.out` files contain the QE `bfgs converged`, `End of BFGS Geometry Optimization`, and `JOB DONE.` markers. The retained F4 outputs lack an accepted BFGS completion; an electronic SCF convergence message or `JOB DONE.` in an individual segment **must not** be interpreted as geometry convergence. F4 remains in the physical-study record but has no accepted final DFT geometry. The retained F2 final common-protocol BFGS run is authoritative; the intermediate damped rescue output is **not** present in this compact copy, although its input, final coordinates, XML and provenance are retained.

### F3 fixed-geometry k-point check

The F3 k-point inputs and outputs are in `F3_kpoint/`. For the **406-atom fixed geometry**, the Γ-point electronic energy is −21008.89276002 Ry and the 2×2×2 electronic energy is −21008.89309016 Ry. The magnitude of their difference is **0.0110635 meV/atom**. Both calculations reached electronic convergence. The 2×2×2 calculation later failed during wavefunction collection with `No space left on device`, so it did **not** terminate cleanly. This is a limited fixed-geometry energy-sensitivity result, not a complete finalist-wide k-point or geometry-convergence demonstration.

### Verification

From the repository root, run:

```bash
python3 validation/scientific_checks/verify_qe_evidence.py
./reproduce.sh preflight
```

Both commands inspect stored inputs and outputs only. Neither launches Quantum ESPRESSO. This is selected original QE evidence, not the complete original QE scheduler scratch tree. All 45 extracted ASE trajectories are included under `raw_md/trajectories/`; their six original archive containers are not included. Original `.out` and `.xml` files were preserved byte-for-byte; QE `.in` files contain portable path settings; accepted final QE CIFs are linked in `finalist_dft_status.csv`, and the accepted final QE CIFs are linked in `finalist_dft_status.csv`; incomplete relaxations are not classified as converged.
