"""Lesson 1. Compare particle filters with the exact Kalman filter."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

from particle_da.filter import rmse, run_filter, simulate
from particle_da.kalman import kalman_means


transition = expm(0.2 * np.array([[0.0, 1.0], [-4.0, -0.4]]))

def advance_oscillator(states):
    return states @ transition.T

if __name__ == "__main__":
    osc_sensors = np.array([0])
    osc_q = np.array([0.025, 0.06])
    osc_r = np.array([0.01])
    prior_mean = np.zeros(2)
    prior_covariance = np.eye(2)
    osc_truth, osc_readings = simulate(
        advance_oscillator, [1.2, 0.0], 120, osc_sensors, osc_q, osc_r, seed=10
    )
    kf = kalman_means(osc_readings, transition, osc_sensors, osc_q, osc_r, prior_mean, prior_covariance)

    for count in (100, 1000, 4000):
        particles = np.random.default_rng(11).multivariate_normal(prior_mean, prior_covariance, count)
        for guided in (False, True):
            estimate, ess = run_filter(
                particles, osc_readings, advance_oscillator, osc_sensors, osc_q, osc_r, 12, guided
            )
            print(f"N={count:4d} | guided={str(guided):5s} | "
                  f"RMSE vs Kalman {rmse(estimate, kf):.3f} | median ESS/N {np.median(ess)/count:.2f}")

    plt.figure(figsize=(9, 3))
    plt.plot(osc_truth[:, 1], label="True velocity")
    plt.plot(kf[:, 1], label="Kalman", alpha=0.8)
    plt.plot(estimate[:, 1], "--", label="Guided particle filter", alpha=0.8)
    plt.xlabel("Assimilation cycle")
    plt.legend()
    plt.tight_layout()
    plt.show()
