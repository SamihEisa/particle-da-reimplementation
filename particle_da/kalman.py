"""Exact mean estimates for the linear-Gaussian reference model."""

import numpy as np


def kalman_means(readings, transition, observed, q, r, mean, covariance):
    measurement = np.eye(len(mean))[observed]
    observation_covariance = np.diag(r)
    identity = np.eye(len(mean))
    means = []
    for reading in readings:
        mean = transition @ mean
        covariance = transition @ covariance @ transition.T + np.diag(q)
        innovation_covariance = measurement @ covariance @ measurement.T + observation_covariance
        gain = np.linalg.solve(innovation_covariance, measurement @ covariance).T
        mean = mean + gain @ (reading - measurement @ mean)
        correction = identity - gain @ measurement
        covariance = (correction @ covariance @ correction.T
                      + gain @ observation_covariance @ gain.T)
        means.append(mean)
    return np.array(means)
