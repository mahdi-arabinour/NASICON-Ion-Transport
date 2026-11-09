# CHGNet-MD multi-temperature finalist protocol

Five finalists were characterized at 600, 800, and 1000 K.
The previously completed 800 K trajectories were reused without
rerunning them, while new 600 and 1000 K trajectories were generated
using the same frozen CHGNet-MD protocol.

All trajectories used the CHGNet 0.3.0 scientific checkpoint, an
NVT ensemble with a Berendsen thermostat, a 2 fs integration time
step, 5 ps equilibration, and 20 ps production, for a total of 25 ps
(12,500 steps). Configurations were stored every 10 steps (0.02 ps).

Periodic trajectories were unwrapped before analysis. Na-ion
displacements were referenced to the mass-weighted center of mass
of the non-Na framework to remove rigid translational drift.
Na tracer diffusivity was estimated from the three-dimensional
Einstein relation MSD = 6Dt using a multiple-time-origin Na MSD.

The frozen primary diffusion fit used lag times from 4 to 14 ps.
Fits over 2-6, 4-8, 6-10, 8-12, and 10-14 ps were retained as
fit-window sensitivity diagnostics.

The same pre-existing diffusion-sampling quality rules used for
the 800 K screen were retained without modification. A temperature
point was marked for review for a nonpositive diffusion slope,
primary-fit R2 below 0.80, diffusion-window coefficient of variation
above 0.50, or maximum-lag Na time-averaged MSD below 1.0 A^2.

For temperature-dependent analysis, ln(D) was fitted against 1/T
using the measured mean production temperature of each trajectory.
Because only three temperatures were sampled, resulting activation
energies are described as apparent CHGNet-MD activation energies,
not definitive experimental activation energies. An apparent
activation energy was designated reportable only when all three
temperature-specific diffusion estimates passed the frozen sampling
quality criteria, the fitted activation energy was positive, and
the three-point Arrhenius fit had R2 >= 0.90. Fit-window-derived
activation energies were retained as a sensitivity diagnostic.

CHGNet-MD diffusivities are interpreted as comparative finite-
temperature machine-learned interatomic-potential transport metrics
and not as direct experimental room-temperature ionic conductivities.

Temperature-specific usable datasets: 15/15.
Apparent activation energies passing the reporting gate:
4/5.
