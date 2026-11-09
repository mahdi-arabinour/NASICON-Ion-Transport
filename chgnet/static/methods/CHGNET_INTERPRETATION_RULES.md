# CHGNet interpretation rules

1. Use CHGNet energy only for orderings of the same composition.
2. Do not rank different compositions by raw CHGNet energy/atom.
3. Prefer CONVERGED_QC_PASS structures for downstream DFT.
4. Retain CONVERGED_QC_REVIEW structures in the reported configurational ensemble; do not silently delete them.
5. Exclude MAX_STEPS structures from quantitative ordering-energy interpretation unless a separately documented continuation calculation is performed.
6. Treat coordination flags as automated review indicators, not as proof of phase instability.
7. Do not call the CHGNet ordering spread a convex-hull, formation-energy, or decomposition-energy result.
8. Do not retrospectively change the ten-candidate set because of CHGNet outcomes.
9. DFT-finalist selection should be transparent and multi-evidence, not a hidden weighted score.
