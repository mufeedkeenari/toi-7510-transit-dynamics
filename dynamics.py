"""Propagate three interacting edge-on planets with an adaptive Newtonian integrator."""

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

G = .0002959122082855911
AU_DAY = 149597870700. / 86400.


@njit(cache=False)
def force(y, masses):
    body = y.reshape(4, 4)
    change = np.empty_like(body)
    change[:, :2] = body[:, 2:]
    change[:, 2:] = 0.
    for i in range(4):
        for j in range(i+1, 4):
            dx = body[j, 0]-body[i, 0]
            dz = body[j, 1]-body[i, 1]
            r2 = dx*dx+dz*dz
            scale = G/(r2*np.sqrt(r2))
            change[i, 2] += masses[j]*scale*dx
            change[i, 3] += masses[j]*scale*dz
            change[j, 2] -= masses[i]*scale*dx
            change[j, 3] -= masses[i]*scale*dz
    return change.ravel()


def integrate(orbits, centers, planets, velocity_times, rtol=1e-13):
    masses = np.r_[1.024, .000954594*orbits[:, 0]]
    coordinates = np.zeros((4, 4))
    for i, (_, period, e, omega, mean) in enumerate(orbits, start=1):
        omega, mean = np.deg2rad([omega, mean])
        anomaly = brentq(lambda x: x-e*np.sin(x)-mean, mean-1., mean+1.)
        n = 2*np.pi/period
        a = np.cbrt(G*masses[:i+1].sum()/n**2)
        b = a*np.sqrt(1-e*e)
        factor = n/(1-e*np.cos(anomaly))
        x, z = a*(np.cos(anomaly)-e), b*np.sin(anomaly)
        dx, dz = -factor*a*np.sin(anomaly), factor*b*np.cos(anomaly)
        c, s = np.cos(omega), np.sin(omega)
        coordinates[i] = np.average(coordinates[:i], axis=0, weights=masses[:i])
        coordinates[i] += [c*x-s*z, s*x+c*z, c*dx-s*dz, s*dx+c*dz]
    coordinates -= np.average(coordinates, axis=0, weights=masses)

    def derivative(_, y):
        return force(y, masses)

    def crossing(i):
        def event(_, y):
            return y[4*i]-y[0]
        return event

    events = [crossing(i) for i in (1, 2, 3)]
    ends = (min(centers.min()-5, velocity_times.min(), -1.),
            max(centers.max()+5, velocity_times.max(), 1.))
    runs = [solve_ivp(derivative, (0., edge), coordinates.ravel(), events=events,
                      method="DOP853", dense_output=True, rtol=rtol, atol=.01*rtol,
                      max_step=2.) for edge in ends]
    if not all(run.success for run in runs):
        raise ValueError("orbit integration failed")
    times = np.empty(len(centers))
    for i in (1, 2, 3):
        crossings = []
        for run in runs:
            states = run.y_events[i-1].reshape(-1, 16)
            crossings.append(run.t_events[i-1][states[:, 4*i+1] > states[:, 1]])
        conjunctions = np.concatenate(crossings)
        for row in np.flatnonzero(planets == i):
            window = conjunctions[abs(conjunctions-centers[row]) <= 4.]
            if len(window) != 1:
                raise ValueError(f"expected one conjunction for transit row {row}")
            times[row] = window[0]
    velocities = np.empty(len(velocity_times))
    before = velocity_times < 0
    for rows, run in zip((before, ~before), runs):
        if rows.any():
            velocities[rows] = -AU_DAY*run.sol(velocity_times[rows])[3]
    return times, velocities
