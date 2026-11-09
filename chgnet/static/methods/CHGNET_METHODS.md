# CHGNet structural-screening methods

Ten explicit cation/Na orderings were evaluated for each of the ten fixed NASICON candidates (100 structures total; 406-410 atoms per structure). Structural relaxation used the MPtrj-pretrained CHGNet scientific checkpoint 0.3.0 through the chgnet Python package (0.3.8). The pretrained model was loaded explicitly by version and executed on NVIDIA L4. Full-cell relaxations used the FIRE optimizer with ASE FrechetCellFilter, a force threshold of 0.05 eV/A, a maximum of 1000 steps, and trajectory logging at every optimizer observation. The run was resume-safe and used independent per-structure result records.

Post-relaxation geometry QC was predefined before analysis. Structures were flagged for review if the minimum interatomic distance was below 1.35 A, if any framework M site had fewer than 5 or more than 7 oxygen neighbors within 2.65 A, or if any Si/P tetrahedral site differed from fourfold oxygen coordination within 2.05 A. A structure was classified as CONVERGED_QC_PASS only when the force criterion and all geometry checks were satisfied. CONVERGED_QC_REVIEW denotes force-converged structures triggering at least one geometry-review criterion. MAX_STEPS classifications denote structures that did not meet the force threshold within 1000 steps.

CHGNet energies were used exclusively to compare alternative orderings of the same composition. For each candidate, ordering energies were referenced to the lowest-energy CONVERGED_QC_PASS structure of that composition. Raw CHGNet energies were not compared between different compositions and were not interpreted as formation energies, decomposition energies, or convex-hull stability. Cross-composition thermodynamics is reserved for the subsequent consistent DFT stage.

Software recorded by the production run: PyTorch 2.7.1+cu128; NumPy 1.26.4; ASE 3.29.0; pymatgen 2026.5.4; CHGNet package 0.3.8; scientific checkpoint 0.3.0.

Recommended citation: Deng B, Zhong P, Jun K, et al. CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling. Nature Machine Intelligence 5, 1031-1041 (2023). DOI: 10.1038/s42256-023-00716-3.
