"""Refine a published three-planet orbit with transit timing and radial velocities."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from dynamics import integrate

DATA = Path(__file__).resolve().parent / "data"
BASE = 2458656.3
PLANETS = ("b", "c", "d")
EPHEMERIDES = [(2458656.32, 11.526), (2458664.09, 22.57), (2459377.88, 48.86)]
JITTER = {"FEROS": 34.3, "HARPS": 19.0, "ESPRESSO": 9.1}
PARAMETERS = ["mass_jupiter", "period_days", "e_sin_omega", "e_cos_omega", "mean_longitude_deg"]


def rows(name):
    with (DATA / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def elements(parameters):
    mass, period, sine, cosine, longitude = np.asarray(parameters).reshape((3, 5)).T
    periapse = np.rad2deg(np.arctan2(sine, cosine))
    return np.column_stack([mass, period, np.hypot(sine, cosine), periapse,
                            (longitude - periapse) % 360])


def orbital_centers(planet, epoch):
    ephemeris = np.asarray(EPHEMERIDES)[planet - 1]
    return ephemeris[:, 0] - BASE + epoch * ephemeris[:, 1]


def draw(path, planet, number, times, timing_sigma, model_epochs, model_transits, vtime,
         seed_residual, fit_residual, test):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.7))
    for i, ax in enumerate(axes.ravel()[:3], 1):
        sel = planet == i
        line = np.polynomial.polynomial.polyfit(number[sel], times[sel], 1)
        trend = lambda epoch: np.polynomial.polynomial.polyval(epoch, line)
        epochs, points = model_epochs[i-1], model_transits[i-1]
        ax.plot(epochs, (points - trend(epochs)) * 1440, lw=1.5, color="#00777d", label="Interacting fit")
        ax.errorbar(number[sel], (times[sel] - trend(number[sel])) * 1440, yerr=timing_sigma[sel] * 1440,
                    marker="o", color="#bc5527", linestyle="none", ms=4, label="Measured")
        ax.set(xlabel="Transit number", ylabel="Timing offset (min)", title=f"Planet {PLANETS[i-1]}")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
    ax = axes[1, 1]
    ax.axhline(0, color="#7d8b90", lw=1, linestyle=":")
    ax.scatter(vtime[~test], fit_residual[~test], color="#8f9da6", s=13, label="Used in fit")
    ax.scatter(vtime[test], seed_residual[test], color="#bc5527", marker="x", label="Published start")
    ax.scatter(vtime[test], fit_residual[test], color="#00777d", s=27, label="Held Doppler points")
    ax.set(xlabel="Days from reference epoch", ylabel="Observed − predicted (m/s)",
           title="Stellar velocity residuals")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("TOI-7510 from transit timing and Doppler measurements", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run(output, budget, hold_phase):
    transits = rows("transit-times.csv")
    velocities = rows("stellar-velocities.csv")
    seed = np.array([[float(row[col]) for col in PARAMETERS] for row in rows("published-start.csv")])
    planet = np.array([PLANETS.index(row["planet"]) + 1 for row in transits])
    number = np.array([int(row["transit_number"]) for row in transits])
    times = np.array([float(row["bjd_tdb"]) - BASE for row in transits])
    timing_sigma = np.array([float(row["uncertainty_days"]) for row in transits])
    velocity_times = np.array([float(row["bjd_tdb"]) - BASE for row in velocities])
    measured = np.array([float(row["velocity_m_s"]) for row in velocities])
    instruments = np.array([row["instrument"] for row in velocities])
    sigma = np.hypot([float(row["uncertainty_m_s"]) for row in velocities],
                     [JITTER[inst] for inst in instruments])
    test = np.zeros(len(velocities), dtype=bool)
    for name in JITTER:
        sequence = np.flatnonzero(instruments == name)
        test[sequence[np.argsort(velocity_times[sequence])][hold_phase::4]] = True
    train = ~test
    centers = orbital_centers(planet, number)

    def prediction(p, precision=2e-10):
        return integrate(elements(p), centers, planet, velocity_times, rtol=precision)

    def apply_offsets(raw):
        offsets = {}
        for name in JITTER:
            group = train & (instruments == name)
            offsets[name] = float(np.average((measured - raw)[group], weights=sigma[group]**-2))
        return offsets, raw + np.array([offsets[name] for name in instruments])

    typical = np.broadcast_to([.08, .05, .04, .04, 5], seed.shape).ravel()
    lower = (seed - [.7,.45,.17,.17,25]).ravel()
    upper = (seed + [1.2,.45,.17,.17,25]).ravel()
    lower[::5] = .001

    def residual(scaled):
        transit, velocity = prediction(scaled * typical)
        residual_velocity = measured - apply_offsets(velocity)[1]
        return np.r_[(times - transit) / timing_sigma, residual_velocity[train] / sigma[train]]

    initial = seed.ravel() / typical
    solved = least_squares(residual, initial, bounds=(lower / typical, upper / typical),
                           diff_step=1e-4, max_nfev=budget, ftol=2e-6, x_scale="jac")
    orbits = elements(solved.x * typical)
    transit_0, velocity_0 = prediction(seed, 1e-12)
    transit, velocity = prediction(solved.x * typical, 1e-12)
    _, velocity_0 = apply_offsets(velocity_0)
    offsets, velocity = apply_offsets(velocity)
    before, after = measured - velocity_0, measured - velocity
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
    report = {"reference_bjd_tdb": BASE, "hold_phase": hold_phase,
              "measured_transits": len(times), "measured_velocities": len(measured),
              "held_velocities": int(test.sum()), "function_evaluations": int(solved.nfev),
              "optimizer_converged": bool(solved.success),
              "start": {"timing_rmse_min": rms(times-transit_0)*1440, "held_velocity_rmse_m_s": rms(before[test]),
                        "training_chi_square": float(np.sum(residual(initial)**2))},
              "refined": {"timing_rmse_min": rms(times-transit)*1440, "held_velocity_rmse_m_s": rms(after[test]),
                          "training_chi_square": float(np.sum(solved.fun**2)), "offsets_m_s": offsets,
                          "elements": orbits.tolist()}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    model_epochs = [np.arange(number[planet == i].min(), number[planet == i].max()+1) for i in (1, 2, 3)]
    grid = np.concatenate(model_epochs)
    ids = np.repeat([1, 2, 3], [len(row) for row in model_epochs])
    timing_curve, _ = integrate(orbits, orbital_centers(ids, grid), ids, velocity_times, rtol=1e-12)
    model_transits = np.split(timing_curve, np.cumsum([len(row) for row in model_epochs])[:-1])
    draw(output / "transit-dynamics.png", planet, number, times, timing_sigma, model_epochs,
         model_transits, velocity_times, before, after, test)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--evaluations", type=int, default=28)
    parser.add_argument("--hold-phase", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    if args.evaluations < 1:
        parser.error("The evaluation budget must be positive.")
    run(args.output, args.evaluations, args.hold_phase)
