"""Lesson 4. Compare publication schedules on the same estimates."""

import numpy as np

from examples.shallow_water import run_wave_experiment
from particle_da.filter import rmse


def publication_metrics(estimates, truth, period, max_age):
    cycle_index = np.arange(len(estimates))
    last_publish = cycle_index - cycle_index % period
    age = cycle_index - last_publish
    eligible = age <= max_age
    return {
        "publications": len(np.unique(last_publish)),
        "mean age in cycles": float(age.mean()),
        "availability": float(eligible.mean()),
        "RMSE while available": rmse(estimates[last_publish[eligible]], truth[eligible]),
    }

if __name__ == "__main__":
    truth, _, wave_estimate, _, unobserved, _ = run_wave_experiment()
    probe = unobserved[len(unobserved) // 2]
    for period in (1, 2, 4, 8):
        metrics = publication_metrics(wave_estimate[:, probe], truth[:, probe], period, max_age=2)
        print(f"Publish every {period} cycle(s) | {metrics}")
