# Exhaustive charge-balanced nominal NASICON candidate grid

## Construction

We sample `Na_n(A_(2-d)D_d)Si_xP_(3-x)O12`. `A` denotes one or two +4 framework elements drawn from Ge, Hf, Sn, Ti, Zr. Five pure hosts plus ten distinct binary framework pairs at seven internal fractions (0.125 to 0.875, step 0.125) give **75 host states**. Nine dopant species (Al, Ca, Ga, In, Mg, Sc, Sr, Y, Zn), each at `d` of 0.05, 0.10, 0.15 or 0.20, and one undoped state, give **37 substitution states**. `x=0,0.2,...,2.8` gives **15 Si/P states**.

The raw Cartesian product contains `75 × 37 × 15 = 41,625` nominal combinations. The framework charge is formally +4; Al/Ga/In/Sc/Y carry +3 and Ca/Mg/Sr/Zn +2. Na content is determined from charge neutrality, ideally `n = 1 + x + (4 - z_D) d`; after four-decimal rounding of mixed-host M occupancies, Na is recomputed from the rounded formula. We retain exactly `1.0 ≤ Na ≤ 3.8`, producing **38,325 unique formulas**. The generated candidate IDs are `NASICON_C_` plus the first 16 uppercase SHA-256 hex digits of the printed formula. No additional undocumented filter is used.

## Previously measured training compositions

Thirty-four grid formulas have canonical nominal compositions matching an input among the 107 aggregated experimental training targets. All 34 remain scored and explicitly flagged as `in_122_training_data=true`; these are in-sample predictions, not independent discovery candidates. The other **38,291** formulas constitute the discovery-eligible pool. A nominal match does not imply the exact same specimen or sample processing.

## Reproducible screening

`python screening/scripts/rebuild_candidate_universe.py` regenerates `candidate_universe.csv`. The `--verify-only` option compares a newly constructed full grid with the published file.

`python ml/scripts/train_and_rank.py` trains ten ExtraTrees and XGBoost fits from 122 records aggregated into 107 targets and predicts all 38,325 formulas. The original ten studied compounds occur among the top 50 discovery-eligible ExtraTrees-ranked formulas, ordered by ascending full-grid median rank and descending predicted log10 conductivity as a tie-breaker. All ten remain in the descriptor applicability domain, but ranking alone does not uniquely determine the chemistry-informed ten-member mechanistic panel.
