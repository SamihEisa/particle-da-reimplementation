"""Lesson 2. Infer hidden coordinates of a chaotic system."""

import matplotlib.pyplot as plt
import numpy as np

from particle_da.filter import rmse, run_filter, simulate


def lorenz_derivative(states):
    x, y, z = states.T
    return np.column_stack((10 * (y - x), x * (28 - z) - y, x * y - (8/3) * z))

def advance_lorenz(states):
    dt = 0.01
    for _ in range(6):
        k1 = lorenz_derivative(states)
        k2 = lorenz_derivative(states + 0.5 * dt * k1)
        k3 = lorenz_derivative(states + 0.5 * dt * k2)
        k4 = lorenz_derivative(states + dt * k3)
        states = states + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
    return states

if __name__ == "__main__":
    lorenz_sensors = np.array([0])
    lorenz_q = np.full(3, 0.12**2)
    lorenz_r = np.array([0.6**2])
    lorenz_truth, lorenz_readings = simulate(
        advance_lorenz, [-8, 8, 27], 180, lorenz_sensors, lorenz_q, lorenz_r, seed=20
    )
    rng = np.random.default_rng(21)
    initial = np.array([-7, 7, 25]) + rng.normal(0, 2, size=(1000, 3))
    open_loop = initial.copy()
    open_means = []
    for _ in lorenz_readings:
        open_loop = advance_lorenz(open_loop) + rng.normal(size=open_loop.shape) * np.sqrt(lorenz_q)
        open_means.append(open_loop.mean(axis=0))
    open_means = np.array(open_means)

    lorenz_estimate, lorenz_ess = run_filter(
        initial, lorenz_readings, advance_lorenz, lorenz_sensors, lorenz_q, lorenz_r, 22
    )
    after_initial_transient = slice(20, None)
    for label, trajectory in (("Open loop", open_means), ("Bootstrap", lorenz_estimate)):
        print(f"{label} | z RMSE after cycle 20: "
              f"{rmse(trajectory[after_initial_transient, 2], lorenz_truth[after_initial_transient, 2]):.2f}")

    plt.figure(figsize=(9, 3))
    plt.plot(lorenz_truth[:, 2], label="True z")
    plt.plot(open_means[:, 2], label="Open-loop z")
    plt.plot(lorenz_estimate[:, 2], "--", label="Assimilated z")
    plt.xlabel("Assimilation cycle")
    plt.legend()
    plt.tight_layout()
    plt.show()
