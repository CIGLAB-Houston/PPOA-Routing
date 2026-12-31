"""RouterBench data, default settings, and performance metrics."""

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .algorithms import ppoa_dmd, ppoa_ftrl


DATA_PATH = Path(__file__).resolve().parents[1] / "Data" / "RouterBench" / "routing.npz"
HORIZON = 4000
STRIDE = 100
BUDGET = 10
EPSILON = 10
DELTA = 0.01
ETA = 2000
SEEDS = (42, 43, 44, 45, 46)


def load_episodes():
    """Return views indexed by episode, round, and model, in dataset order."""
    with np.load(DATA_PATH, allow_pickle=False) as data:
        rewards = data["rewards"]
        energy = data["energy"]
        offline = data["offline_rewards"].astype(np.float64)

    if rewards.shape != (47996, 11) or energy.shape != rewards.shape:
        raise ValueError("Expected 47,996 rows and 11 models in both matrices.")
    if offline.shape != (440,) or not np.all(np.isfinite(offline) & (offline > 0)):
        raise ValueError("Expected 440 positive offline rewards.")

    def windows(matrix):
        view = sliding_window_view(matrix, HORIZON, axis=0)
        return view[::STRIDE].swapaxes(1, 2)

    return windows(rewards), windows(energy), offline, float(energy.max())


def evaluate(algorithm, seeds=SEEDS, dmd_init=100, *, epsilon=EPSILON, delta=DELTA):
    rewards, energy, offline, bound = load_episodes()
    settings = dict(budget=BUDGET, eta=ETA, epsilon=epsilon, delta=delta, bound=bound)
    if algorithm == "PPOA-DMD":
        run = ppoa_dmd
        settings["mu_init"] = dmd_init
    elif algorithm == "PPOA-FTRL":
        run = ppoa_ftrl
    else:
        raise ValueError(f"Unknown algorithm {algorithm}")

    rows = []
    for seed in seeds:
        totals = run(rewards, energy, seed=seed, **settings)
        rows.append({
            "algorithm": algorithm,
            "seed": seed,
            "mu_init": settings.get("mu_init", 0),
            "avg": float(totals.reward.mean() / offline.mean()),
            "cr": float(np.min(totals.reward / offline)),
            "violating_episodes": int(np.count_nonzero(totals.energy > BUDGET)),
            "episodes": len(offline),
            "peak_energy_kwh": float(totals.energy.max()),
            "peak_episode": int(totals.energy.argmax()) + 1,
        })
    return rows


def summarize(rows):
    """Report the mean and the distances to both extrema across seeds."""
    result = {
        "algorithm": rows[0]["algorithm"],
        "mu_init": rows[0]["mu_init"],
        "seeds": len(rows),
    }
    for key in ("avg", "cr"):
        values = np.array([row[key] for row in rows])
        mean = values.mean()
        result[key] = float(mean)
        result[f"{key}_lower_error"] = float(mean - values.min())
        result[f"{key}_upper_error"] = float(values.max() - mean)
    result["violating_episodes"] = sum(row["violating_episodes"] for row in rows)
    result["episodes"] = sum(row["episodes"] for row in rows)
    return result
