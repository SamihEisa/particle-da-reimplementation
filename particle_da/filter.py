"""A sequential particle filter with a diagonal-noise observation model."""

import numpy as np
from scipy.special import logsumexp

def simulate(advance, initial_state, count, observed, q, r, seed):
    rng = np.random.default_rng(seed)
    state = np.array(initial_state, dtype=float)
    truth, readings = [], []
    for _ in range(count):
        state = advance(state[None, :])[0] + rng.normal(size=state.size) * np.sqrt(q)
        truth.append(state.copy())
        readings.append(state[observed] + rng.normal(size=len(observed)) * np.sqrt(r))
    return np.array(truth), np.array(readings)

def particle_step(particles, reading, advance, observed, q, r, rng, guided=False):
    """Assimilate one observation and return particles, posterior mean, and ESS."""
    predicted = advance(particles)
    proposals = predicted + rng.normal(size=predicted.shape) * np.sqrt(q)

    if guided:
        predictive_variance = q[observed] + r
        innovation = reading - predicted[:, observed]
        gain = q[observed] / predictive_variance
        conditional_variance = q[observed] * r / predictive_variance
        proposals[:, observed] = (predicted[:, observed] + gain * innovation
                                  + rng.normal(size=innovation.shape) * np.sqrt(conditional_variance))
        log_weights = -0.5 * np.sum(innovation**2 / predictive_variance, axis=1)
    else:
        residual = reading - proposals[:, observed]
        log_weights = -0.5 * np.sum(residual**2 / r, axis=1)

    # Gaussian normalising factors are common to all particles in each branch.
    weights = np.exp(log_weights - logsumexp(log_weights))
    mean = weights @ proposals
    ess = 1.0 / np.sum(weights**2)

    # Systematic resampling with one shared random offset.
    positions = (rng.random() + np.arange(len(weights))) / len(weights)
    cumulative = weights.cumsum()
    cumulative[-1] = 1.0
    parents = np.searchsorted(cumulative, positions, side="right")
    return proposals[parents], mean, ess

def run_filter(initial_particles, readings, advance, observed, q, r, seed, guided=False):
    rng = np.random.default_rng(seed)
    particles = initial_particles.copy()
    means, ess = [], []
    for reading in readings:
        particles, mean, effective_size = particle_step(
            particles, reading, advance, observed, q, r, rng, guided
        )
        means.append(mean)
        ess.append(effective_size)
    return np.array(means), np.array(ess)

def rmse(estimate, reference):
    return float(np.sqrt(np.mean((estimate - reference)**2)))
