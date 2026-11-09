# Primary-source verification of 122 measurements

The authors confirm that each of the 122 retained conductivity records was checked
against its original primary scientific source. All records use the single field
`evidence_class` with value `A1_FULL_PRIMARY_VERIFIED`.

Figure-derived measurements are verified primary-source values. Their source-location
field records this fact without implying that a plotted value is independently
precise beyond the source figure's resolution.

The DOI, source location, conductivity component, measurement method, temperature,
composition, and original measured conductivity are preserved in
`source_references.csv`. The redundant URL (typically derivable from the DOI)
and sparse provenance-note fields have been consolidated into `source_location`.

This is the authors' source-review statement, not a claim that repository
validation software independently revisited each publication.

## Correction to citation attribution

For RAW_0252 only, author-confirmed direct citation is He et al. (2025), DOI `10.1002/aenm.202403877`, rather than the archived Boehm (1981) DOI; see `verified_direct_source_amendments.csv`. The historical response, DOI grouping, endpoint flag and 23 C label remain unchanged to document the completed modeling protocol. The source reports a **room-temperature total conductivity** measurement, not an explicitly stated numerical 23 C condition. The original A1 grade is an author-review label and not a license to silently rewrite frozen modeling results.

## Five source-locator audit annotations (7 November 2026)

RAW_0275/0276 have exact numbers in the 2021 publisher abstract (one room-temperature datum, one 25 C datum with rounding to the frozen value). RAW_0300/0301/0302 have original Lu 2019 Figure 3a source locations and **approximate graph consistency only**; their precise data extraction is not independently reproduced. The source figure identifies total conductivity but their original generic-component labels and cohort flags were retained unchanged for analytical reproducibility. These clarifications do not alter the existing A1 author-review grades or claim that all graph points were digitized. See `verified_numeric_locator_evidence.csv`.
