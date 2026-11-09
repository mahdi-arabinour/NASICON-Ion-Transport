# 122-measurement NASICON screening: top-100 analysis region and CHGNet chemistry panel

## Screening inputs and top-100 analysis-pool definition

122 literature conductivity measurements yield 107 targets and ten features. Ten-seed ExtraTrees and XGBoost models score all 38,325 nominal formulas. Of these, 34 match a training target, leaving 38,291 discovery-eligible formulas. The equal-weight ensemble performs best on the three reported repeated grouped-validation schemes and is the primary ranking. Sort unseen candidates by ten-seed full-grid median *ensemble* rank, breaking ties by higher ensemble mean log10 conductivity, to obtain the primary `top100_ensemble_comparison.csv`. The first 50 are a nested output in `top50_comparison.csv`; `top50_extratrees_comparison.csv` documents model-choice sensitivity. All ranks refer to the complete 38,325-formula universe.

The documented design grid contains 41,625 nominal combinations and retains all 38,325 distinct formulas after charge neutrality and the sodium range restriction. There are no additional unexplained omissions. See `../composition_space/ENUMERATION.md`.

## Ten CHGNet-investigated compositions and primary-model ranking

All ten investigated compositions occur in the primary ensemble top 100 and nine in its first 50. The remaining Ca0.10/Hf member is ensemble discovery-pool position 72 (full-grid median rank 74.5); it is retained for the Ca-loading and host-chemistry comparisons, not misdescribed as primary top-50. All ten appear in the separate ExtraTrees top 50, lie inside the descriptor applicability domain, and can be represented with exact 20-formula-unit occupations. The panel contains matched dilute Ga/In, a four-case Ca dose-by-Zr/Hf framework comparison, Y and Sr references, and two nonmatched Zn chemistry examples. There is no uniquely specified optimization algorithm that selects these ten; model rankings are not dated prospective evidence.

| ID | Formula | ET median rank | Equal-weight blend rank | AD | Comparison role | DFT finalist | DFT status |
|---:|---|---:|---:|---|---|---|---|
| 1 | `Na3.45Ga0.05Zr1.95Si2.4P0.6O12` | 2.5 | 17 | inside | Dilute Ga3+ in Zr host: matched Ga/In comparison | F2 | CONVERGED |
| 2 | `Na3.45In0.05Zr1.95Si2.4P0.6O12` | 2.5 | 1 | inside | Dilute In3+ in the same Zr/Si/P/Na host: matched Ga/In comparison | F1 | CONVERGED |
| 3 | `Na3.4Ca0.1Zr1.9Si2.2P0.8O12` | 6 | 26 | inside | Ca2+ at 0.10 in Zr: concentration comparison with 0.05 Ca | F4 | NOT_CONVERGED |
| 4 | `Na3.4Hf1.9Zn0.1Si2.2P0.8O12` | 8.5 | 38 | inside | Zn2+ in Hf; the Zr-containing Zn example has different loading and is not a matched host control | F5 | CONVERGED |
| 5 | `Na3.4Y0.2Zr1.8Si2.2P0.8O12` | 7 | 34.5 | inside | Y3+ substitution in Zr: trivalent reference chemistry, not an Sr-matched control | - | NOT_ATTEMPTED |
| 6 | `Na3.3Ca0.05Zr1.95Si2.2P0.8O12` | 34 | 3.5 | inside | Ca2+ at 0.05 in Zr: concentration comparison with 0.10 Ca | F3 | CONVERGED |
| 7 | `Na3.4Sr0.1Zr1.9Si2.2P0.8O12` | 38.5 | 48 | inside | Sr2+ in Zr: separate alkaline-earth reference chemistry | - | NOT_ATTEMPTED |
| 8 | `Na3.3Ca0.05Hf1.95Si2.2P0.8O12` | 16 | 23 | inside | Ca2+ at 0.05 in Hf: Zr/Hf framework contrast | - | NOT_ATTEMPTED |
| 9 | `Na3.4Ca0.1Hf1.9Si2.2P0.8O12` | 16.5 | 74.5 | inside | Ca2+ at 0.10 in Hf: two-factor Ca-loading / host contrast | - | NOT_ATTEMPTED |
| 10 | `Na3.5Zn0.15Zr1.85Si2.2P0.8O12` | 40 | 11 | inside | Zn2+ in Zr; Hf-bearing example has different Zn loading and Na compensation | - | NOT_ATTEMPTED |

## Model-based checks

- Ten studied materials in the primary ensemble top 50: **9/10**.
- In the primary ensemble top 100: **10/10**.
- In the secondary ExtraTrees top 50: **10/10**.
- In the actual ExtraTrees top ten: **5/10**.
- Inside the present descriptor applicability domain: **10/10**.

The formula ranked first under ExtraTrees contains Al; it was not investigated atomistically. The Al formula also appears in the primary ensemble top50 but is not its leading row. Top rank alone does not optimize mechanistic contrast. ML scores do not establish experimental transport performance or phase stability.

**Reporting boundary:** this is a present-model evaluation of the ten materials with completed physical calculations; it does not imply that a unique numerical algorithm selected exactly these ten compositions. Retained CHGNet, MD and DFT outputs are not modified.
