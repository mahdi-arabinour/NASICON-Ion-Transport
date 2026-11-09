# Structural-template provenance

## Parent framework

The equal-ordering ensemble starts from monoclinic NZSP in space group C2/c (No. 15).
The crystallographic framework is consistent with the classic NASICON structure report:

J. P. Boilot, G. Collin, Ph. Colomban, "Crystal structure of the true nasicon: Na3Zr2Si2PO12," *Materials Research Bulletin* 22 (1987) 669-676. DOI: 10.1016/0025-5408(87)90116-4.

Publisher landing page:
https://www.sciencedirect.com/science/article/pii/0025540887901164

## Numerical refinement used by the generator

The explicit lattice parameters, coordinates, and refined Na occupancies encoded in
`generate_structures.py` are from the monoclinic NZSP refinement reported by:

A. J. Adetona et al., "Effect of ZrO2 stoichiometry on the structural and electrical properties of Na3Zr2-xSi2PO12-2x solid electrolyte," *Journal of the European Ceramic Society* 44 (2024) 2989-2997. DOI: 10.1016/j.jeurceramsoc.2023.12.071.

Open institutional repository record and published-version PDF:
https://eprints.whiterose.ac.uk/id/eprint/207437/

Values encoded in the fixed generator include a = 15.634 A, b = 9.043 A,
c = 9.230 A, beta = 123.630 degrees, and the asymmetric-site coordinates/occupancies
preserved in `PARENT_C2C_REFINEMENT_ASYMMETRIC.cif`.

## Transformation into candidate structures

The experimental parent contains occupational disorder. It is not directly relaxed.
The generator converts it into explicit P1 structures using:

- a fixed determinant-5 supercell (20 formula units),
- exact candidate stoichiometry,
- explicit M-site substitutions,
- explicit Si/P assignments,
- explicit Na1/Na2/Na3 occupancy patterns,
- fixed random seeds 5101-5110 for each candidate.

Every resulting structure has a deterministic occupation fingerprint and CIF SHA-256 in
`structure_registry.csv`.
