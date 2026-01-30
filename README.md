# Dual LQR

The goal is to run some simulation logic and experiments for dual control of uncertain LQR.

## Getting started (uv)

This repo is set up to work well with `uv`, a fast Python project manager.

### Install uv

Pick one of the following install methods:

macOS/Linux (standalone installer):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Homebrew (macOS):

```bash
brew install uv
```

### Sync dependencies

From the repo root, create or update the project environment and install dependencies (uv re-locks by default):

```bash
uv sync
```

To avoid re-locking and use the existing `uv.lock`, use:

```bash
uv sync --frozen
```

If you want uv to verify that `uv.lock` matches `pyproject.toml` (and error if it does not), use:

```bash
uv sync --locked
```

### Run the scripts

Run the value-iteration demo (this will lock + sync automatically if needed):

```bash
uv run python main.py
```

Run the dynamic-programming prototype:

```bash
uv run python dp.py
```

## dp.py overview (high level)

`dp.py` implements a finite-horizon dynamic-programming loop for an uncertain
1D LQR system using a belief state.

At a high level it:

- Defines a `System` with LQR stage/terminal costs and a stochastic dynamics
  model where the unknown parameter is tracked via a posterior mean/variance.
- Represents state as `(position, mean, variance)` so uncertainty about the
  system parameter is part of the state.
- Works backward in time with Bellman recursion. For each time step it:
  - Samples states from a box in the belief space.
  - Approximates the optimal action by brute-force search over candidate actions
    plus a local continuous optimizer (BFGS).
  - Estimates the value target as `stage_cost + E[V_next(step(state, action))]`.
  - Fits a small MLP value function to those targets with SGD.
- Returns the list of value functions and training losses, and visualizes
  value-function contours over a grid of states.

General principles illustrated:

- **Bellman optimality**: value is immediate cost plus expected optimal future
  value.
- **Uncertainty-as-state**: treat unknown parameters via belief updates and
  include them in the state for planning.
- **Sampling + function approximation**: use Monte Carlo rollouts and a neural
  value function to scale beyond closed-form solutions.
