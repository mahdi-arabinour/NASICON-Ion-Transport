# CHGNet-MD 800 K screening protocol

Ten NASICON candidates were evaluated using the lowest-energy clean
CONVERGED_QC_PASS ordering identified by the preceding CHGNet structural
relaxation stage. Molecular dynamics used the frozen CHGNet 0.3.0 model
checkpoint on an NVIDIA L4 GPU.

Each trajectory used an NVT ensemble with a Berendsen thermostat,
a target temperature of 800 K, a 2 fs integration time step, 5 ps
equilibration, and 20 ps production, for a total of 25 ps (12,500 steps).
Configurations were stored every 10 steps (0.02 ps).

Periodic atomic trajectories were unwrapped before analysis. Na-ion
displacements were referenced to the mass-weighted center of mass of the
non-Na framework to remove rigid drift. Na tracer diffusivity was estimated
from the three-dimensional Einstein relation MSD = 6Dt using a
multiple-time-origin Na MSD. The primary linear fit used lag times from
4 to 14 ps. Fits over 2-6, 4-8, 6-10, 8-12, and 10-14 ps were additionally
evaluated as a fit-window sensitivity diagnostic.

The resulting CHGNet-MD diffusivities are interpreted as comparative
finite-temperature MLIP screening metrics and are not treated as direct
experimental room-temperature ionic conductivities.
