# 122-measurement NASICON screening: defensible model ranking and atomistic panel

## Eligible input, prediction model and exact ranks

The accepted experimental cohort comprises **122** near-room-temperature conductivity measurements aggregated into **107** unique nominal-composition targets using the median log10 conductivity. The model uses ten composition-derived features. A deterministic charge-neutrality generator enumerates **38,325** unique NASICON formulas from a raw product of 41,625 parameter settings, subject to 1.0 <= Na <= 3.8. Among these, **34** are nominal matches to the training targets and are not discovery-eligible. The remaining **38,291** are ranked by an equal-weight ExtraTrees/XGBoost ensemble fitted to the 107 training targets using ten seeds. The sorting rule is ascending median *full-grid* ensemble rank with descending mean ensemble log10 conductivity as the tie-breaker. Seeded full-grid ranks are not the same quantity as ordinal positions among the 38,291 training-unseen formulas.

The **top 100** of the discovery-eligible ranking is the primary *high-priority analysis pool* (100/38,291 = 0.2612%). It is a practical, selective screening window that allows examination of multiple doping and host-chemistry comparisons, rather than an independently optimized statistical cutoff. Its exact membership is archived in `top100_ensemble_comparison.csv`. Ninety-nine of the 100 are classified inside the stated descriptor applicability domain and one is at its boundary. The top 50 remains an explicitly labeled nested subset and sensitivity table, not the required source of every studied member.

## Why the ten investigated compositions are scientifically informative

The ten atomistically investigated formulas all lie inside this model-ranked top 100; nine lie in the first 50. All ten are inside the descriptor applicability domain and have formal charge balance and occupancies that are integral in a 20-formula-unit atomistic cell. The ten cases organize into a **comparative chemistry panel** (not the ten highest predicted values):

- **Two matched In/Ga cases** at 0.05 M-site substitution in the same Zr/Na/Si/P host. This pair enables a specific dopant-identity structural comparison.
- **Four Ca cases in a two-by-two host/loading matrix:** Ca = 0.05 and 0.10, each in Zr and Hf. This makes the Ca0.10/Hf case scientifically useful despite its ensemble discovery position 72. Charge balance couples Ca loading to Na stoichiometry, so transport differences cannot be assigned exclusively to Ca loading.
- **Two additional chemistry references:** Y0.20-Zr (trivalent) and Sr0.10-Zr (divalent). These are broad comparison chemistries, not otherwise matched experimental controls.
- **Two Zn-containing framework examples:** Zn0.10-Hf and Zn0.15-Zr. They expand chemical coverage but are *not a controlled Zr-for-Hf pair*, because Zn loading and Na content also differ.

The ten are limited to unmixed Zr or Hf framework chemistries to make a consistent 10-ordering-per-formula CHGNet study tractable. This is a descriptive physical comparison design, not a unique global multiobjective optimization. Different choices within the top 100 would also be scientifically possible. The model estimates nominal-composition trends rather than synthesis feasibility, structural phase stability or experimentally realized pellet conductivity.

## Critical ranking and model-sensitivity qualifications

The ten investigated members have ensemble discovery positions **1, 3, 9, 15, 21, 24, 32, 36, 46 and 72**. Their worst full-grid ensemble rank across the ten seeded fits is at most **84**, so each member remains within the top 100 for all ten seeds. Nonetheless, independent model families differ substantially: all ten lie inside ExtraTrees' own top 50, but only eight lie inside XGBoost's own top 100. The Ca0.10/Hf member is ensemble position 72, ExtraTrees position 16 and XGBoost position 170. Its inclusion is for the complete Ca/host comparison, not proof of model consensus.

**Selection-history safeguard:** The final 122-target screen verifies the ranking of ten compositions with completed CHGNet/DFT evidence; it does not establish that the final ensemble prospectively and uniquely chose this atomistic panel. The defensible scientific claim is **high-priority model membership plus explicit comparative-chemistry rationale**, not an invented chronological selection algorithm. Neither the ranking threshold nor panel design should be described as preregistered unless an appropriate contemporaneous protocol is available.

## Machine-readable provenance and audit commands

The following are the authoritative current-release artifacts:

- `screening/scripts/rebuild_candidate_universe.py --verify-only`: reproduce and compare the exact 38,325-formula universe.
- `screening/predictions/candidate_predictions.csv`: scored formulas, median ranks and applicability metrics.
- `screening/selected_10/top100_ensemble_comparison.csv`: all 100 model-prioritized eligible formulas.
- `screening/selected_10/TOP100_TO_TEN_REVIEW.csv`: exact ten-formula membership, positions, model agreement, charge balance, 20-FU integrality and chemistry purpose.
- `screening/scripts/audit_top100_chemistry_panel.py`: deterministic source-only audit with no model refitting or atomistic calculations.
- `screening/selected_10/TOP100_TO_TEN_REVIEW_SUMMARY.json`: automatically generated counts.

The original candidate IDs, CHGNet configurations, MD trajectories, and QE calculations have not been changed by this evidence review.
