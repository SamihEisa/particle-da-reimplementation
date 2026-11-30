# Particle data assimilation examples in Python

Reimplement three ParticleDA.jl examples and use the same filter in a digital-twin replay. Start with a Kalman reference, move to a chaotic system, then reconstruct a spatial wave field from sparse measurements. All observations are synthetic and generated with fixed random seeds.

The examples run in a single Python process. The shallow-water case uses a 25 × 25 periodic grid and independent process noise. The original paper uses a different wave model and benchmarks distributed execution. The atmospheric and MPI experiments are outside this tutorial.

## Setup

Use Python 3.10 or later. Run these commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell, then install the dependencies.

```bash
python -m pip install -r requirements.txt
```

The first three examples open Matplotlib figures. Close each figure to return to the shell.

## Follow the implementation

| Lesson | Run from the repository root | Read and try |
|---|---|---|
| 1. Damped oscillator | `python -m examples.oscillator` | Read [the particle filter](particle_da/filter.py) beside [the oscillator](examples/oscillator.py) and [the Kalman reference](particle_da/kalman.py). Compare RMSE against the Kalman mean and median ESS at 100, 1,000, and 4,000 particles. Increase measurement noise and rerun. |
| 2. Lorenz-63 | `python -m examples.lorenz63` | In [the Lorenz example](examples/lorenz63.py), follow the RK4 transition and the filter observing only `x`. Compare error in hidden coordinate `z` with and without assimilation. |
| 3. Shallow-water wave | `python -m examples.shallow_water` | In [the wave example](examples/shallow_water.py), map station readings to grid cells and compare reconstructed elevation at unobserved cells. Change the number or placement of stations. |
| 4. Publication replay | `python -m examples.publication_replay` | In [the replay](examples/publication_replay.py), use the same assimilated wave states with several publication schedules. Compare estimate age, availability, and RMSE while an estimate is available. The replay measures age in model cycles. |

[The original tutorial notebook](notebooks/ParticleDA_Reimplementation_Tutorial.ipynb) contains the derivations, plots, exercises, and executed outputs. The scripts use the same models and random seeds. As numerical libraries and platforms vary, treat the reported values as reference results.

## How the code fits together

- `particle_step` advances the ensemble, evaluates the observation, computes the weighted mean and effective sample size, and resamples. Each particle occupies one row.
- `run_filter` repeats that update over a finite replay. Each model supplies the deterministic transition through `advance`. The current examples assume independent Gaussian noise, distinct coordinate observations, and a regular observation clock.
- The Kalman reference uses the same transition and noise settings as the oscillator. The wave replay uses the same assimilation output for every publication schedule.

## Move it to your GitHub account

Create an **empty** repository named `particle-da-reimplementation` in your account. From the extracted project directory, initialise and push the files. Replace `YOUR-USERNAME` with your GitHub username.

```bash
git init -b main
git add .
git commit -m "Add particle data assimilation tutorial"
git remote add origin https://github.com/YOUR-USERNAME/particle-da-reimplementation.git
git push -u origin main
```

## Source

The tutorial is based on [Giles et al. (2024), *ParticleDA.jl v.1.0*](https://doi.org/10.5194/gmd-17-2427-2024). Compare the Python code with the original [Julia repository](https://github.com/Team-RADDISH/ParticleDA.jl) and its [filtering loop](https://github.com/Team-RADDISH/ParticleDA.jl/blob/main/src/ParticleDA.jl#L243-L331).
