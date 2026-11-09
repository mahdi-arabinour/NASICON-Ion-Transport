# Third-party pseudopotentials and attribution

These ten UPF files are the original SSSP 1.3.0 PBE Efficiency pseudopotentials
used by the archived NASICON Quantum ESPRESSO calculations. The SHA-256 of every
file matches `validation/THIRD_PARTY_PSEUDOPOTENTIAL_SHA256.txt`; its MD5 also
matches `SSSP_1.3.0_PBE_efficiency.json`. The UPF files are the only canonical
binaries; no alternative copies are retained in this repository.

| Elements | Upstream family | Underlying license |
|---|---|---|
| Na, Ca, Zn, Zr | GBRV | GPL-3.0 |
| In, O | PSlibrary 0.3.1 | GPL-2.0-or-later |
| Ga, Si, P | PSlibrary 1.0.0 | GPL-2.0-or-later |
| Hf | PseudoDojo | CC BY 4.0 |

Attribution: G. Prandini et al., *npj Computational Materials* **4**, 72
(2018), SSSP 1.3.0 PBE Efficiency; K. Garrity et al., *Computational Materials
Science* **81**, 446 (2014), GBRV; A. Dal Corso, *Computational Materials
Science* **95**, 337 (2014), PSlibrary; M. J. van Setten et al.,
*Computer Physics Communications* **226**, 39 (2018), PseudoDojo.

Official SSSP page and per-family license notices:
https://legacy.materialscloud.org/discover/sssp
https://sources.debian.org/src/quantum-espresso-data-sssp/1.3.0-3/LICENSE.txt

License texts: https://www.gnu.org/licenses/gpl-3.0.html ;
https://www.gnu.org/licenses/old-licenses/gpl-2.0.html ;
https://creativecommons.org/licenses/by/4.0/legalcode

These third-party licenses do **not** grant redistribution rights for other
materials in this NASICON research repository. Public release of the *whole*
package remains subject to author/institutional approval and source-data rights
review. This file identifies upstream rights holders rather than relicensing
third-party work under the authors' license.
