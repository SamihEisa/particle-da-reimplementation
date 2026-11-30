"""Lesson 3. Reconstruct a wave field from sparse surface observations."""

import matplotlib.pyplot as plt
import numpy as np

from particle_da.filter import rmse, run_filter, simulate


side = 25
area = side**2
dt = 0.05
axis = np.arange(side) * (2*np.pi / side)
xx, yy = np.meshgrid(axis, axis, indexing="ij")
frequency = np.fft.fftfreq(side, d=1/side)
kx, ky = np.meshgrid(frequency, frequency, indexing="ij")
wave_number = np.hypot(kx, ky)
cosine = np.cos(wave_number * dt)
sine_over_k = np.divide(
    np.sin(wave_number * dt), wave_number,
    out=np.full_like(wave_number, dt), where=wave_number != 0
)
cosine_minus_one_over_k2 = np.divide(
    2 * np.sin(wave_number * dt / 2)**2, wave_number**2,
    out=np.full_like(wave_number, dt**2 / 2), where=wave_number != 0
)

def advance_wave(states):
    grids = states.reshape(-1, 3, side, side)
    eta, u, v = np.moveaxis(np.fft.fft2(grids, axes=(-2, -1)), 1, 0)
    divergence = 1j * (kx*u + ky*v)
    eta_next = cosine*eta - sine_over_k*divergence
    integral_eta = sine_over_k*eta - cosine_minus_one_over_k2*divergence
    transformed = np.stack((eta_next, u - 1j*kx*integral_eta, v - 1j*ky*integral_eta), axis=1)
    return np.fft.ifft2(transformed, axes=(-2, -1)).real.reshape(states.shape)

def wave_bump(cx, cy, amplitude):
    dx = (xx - cx + np.pi) % (2*np.pi) - np.pi
    dy = (yy - cy + np.pi) % (2*np.pi) - np.pi
    return amplitude * np.exp(-(dx**2 + dy**2) / (2 * 0.45**2))


def run_wave_experiment():
    """Generate and assimilate synthetic water-level observations."""
    # Check that a constant surface with zero velocity is stationary.
    flat = np.r_[np.ones(area), np.zeros(2*area)][None, :]
    np.testing.assert_allclose(advance_wave(flat), flat, atol=1e-12)

    rng = np.random.default_rng(31)
    stations = np.sort(rng.choice(area, 15, replace=False))
    wave_q = np.full(3*area, 0.002**2)
    wave_r = np.full(len(stations), 0.012**2)
    truth, readings = simulate(
        advance_wave, np.r_[wave_bump(2.1, 3.0, 1.0).ravel(), np.zeros(2*area)],
        48, stations, wave_q, wave_r, 32
    )

    wave_particles = np.zeros((180, 3*area))
    for particle in wave_particles:
        cx, cy = rng.normal([1.7, 2.65], [0.42, 0.42])
        particle[:area] = wave_bump(cx, cy, rng.uniform(0.65, 1.15)).ravel()

    unassimilated = wave_particles.mean(axis=0, keepdims=True)
    wave_open = []
    for _ in readings:
        unassimilated = advance_wave(unassimilated)
        wave_open.append(unassimilated[0])
    wave_open = np.array(wave_open)

    wave_estimate, ess = run_filter(
        wave_particles, readings, advance_wave, stations, wave_q, wave_r, 33, guided=True
    )
    unobserved = np.setdiff1d(np.arange(area), stations)
    return truth, wave_open, wave_estimate, stations, unobserved, ess

if __name__ == "__main__":
    truth, wave_open, wave_estimate, stations, unobserved, ess = run_wave_experiment()
    print(f'Median ESS / particle count: {np.median(ess) / 180:.2f}')
    for label, estimate_field in (("Open loop", wave_open), ("Guided filter", wave_estimate)):
        print(f"{label} | unobserved elevation RMSE: "
              f"{rmse(estimate_field[:, unobserved], truth[:, unobserved]):.3f}")

    cycle = 28
    fields = [values[cycle-1, :area].reshape(side, side) for values in (truth, wave_open, wave_estimate)]
    limit = max(np.abs(field).max() for field in fields)
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    station_rows, station_cols = np.unravel_index(stations, (side, side))
    for axis_plot, field, title in zip(axes, fields, ("Truth", "Open loop", "Guided filter")):
        image = axis_plot.imshow(field, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis_plot.scatter(station_cols, station_rows, s=12, c="black", marker="+")
        axis_plot.set_title(title)
    figure.colorbar(image, ax=axes, label="Surface elevation", shrink=0.8)
    plt.show()
