# Learning orbital dynamics from the transit times of TOI-7510

I wanted to understand why three planets that orbit on regular-looking schedules can still transit early or late by hours. This study uses measured transit times and Doppler velocities to refine one interacting orbit model of TOI-7510. It starts from the published orbital estimates and checks the resulting model on Doppler measurements withheld from the fit.

![Three transit timing curves and a comparison of held Doppler residuals](docs/transit-dynamics.png)

## Run the analysis

```sh
python -m pip install -r requirements.txt
python study.py
```

The input tables are included and the fit runs offline. It writes the fitted parameters and errors to `output/results.json` and produces the figure. Allow several minutes for the numerical fit. The default uses up to 28 optimizer evaluations, each of which can require several numerical orbit integrations. With `--hold-phase 1` you can change which Doppler rows are withheld.

## What happened in the default run

| | Published starting elements | Local refinement |
| --- | ---: | ---: |
| Timing RMS error, 18 fitted transits | 826.8 min | 1.38 min |
| Velocity RMS error, 13 held Doppler measurements | 41.2 m/s | 43.7 m/s |

The rounded Table 6 starting values accumulate large timing offsets when propagated in this planar model. Refinement recovers the timing pattern while the Doppler error rises slightly on the held observations. The 28-evaluation budget was reached, so the table reports the attained solution. Tightening the final integration tolerance tenfold changed the transit predictions by at most 0.004 seconds. The starting orbit was informed by the published observations, and the Doppler holdout measures the effect of this local refit on one split.

## What goes into one orbit

- Initialize the planets in period order using the rounded osculating estimates in the original paper. Convert Jacobi elements to Cartesian positions and velocities, then integrate the Newtonian equations for the star and the three planets using SciPy's DOP853 solver. Numba compiles the force loop.
- Use an edge-on planar model. A transit occurs when the planet crosses the projected stellar position on the observer's side. A Doppler measurement probes the star's line-of-sight velocity. The fit uses both, with one offset per spectrograph and fixed instrument jitter.
- Keep every fourth Doppler observation from each instrument outside the objective. Fit the instrument offsets on the remaining rows. The figure shows transit offsets relative to a straight-line ephemeris from the timings, and plots the withheld velocity residuals alongside the training residuals.

This is a local refinement of a published starting point. It illustrates the dynamics and how the two kinds of measurements constrain the fit. The planar approximation and fixed stellar mass and jitter are simplifications, and the project does not estimate the full posterior or orbital stability.

## Data and credit

Rafael Brahm and collaborators published the measurements in *The Astrophysical Journal Letters* **995**, L43 (2025), CC BY 4.0. The included CSVs transcribe the radial velocities from Table 1, the measured timings from Tables 3–5, and the starting elements from Table 6. Upper and lower reported timing uncertainties are averaged. The independent integration, refinement, withheld velocity comparison, and figure are the analysis here. [Paper and source tables](https://doi.org/10.3847/2041-8213/ae2603) · [License](https://creativecommons.org/licenses/by/4.0/)

## Software license

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

The three CSVs in `data/` transcribe tables by Brahm et al. and retain the source article's CC BY 4.0 license.
