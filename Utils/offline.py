"""Recompute the cached RouterBench benchmark with scalar dual search."""

import numpy as np

from .experiment import BUDGET, load_episodes


def offline_reward(rewards, energy, budget, steps=40):
    """Search for a feasible model assignment and repair the last overrun."""
    if budget < 0:
        raise ValueError("The energy budget must be nonnegative.")
    rewards = rewards.astype(np.float64)
    energy = energy.astype(np.float64)
    rows = np.arange(len(rewards))

    def select(price):
        scores = rewards - price * energy
        model = scores.argmax(axis=1)
        serve = scores[rows, model] > 0
        gains = np.where(serve, rewards[rows, model], 0)
        costs = np.where(serve, energy[rows, model], 0)
        return gains, costs

    low, high = 0.0, 1.0
    gains, costs = select(low)
    if costs.sum() <= budget:
        return gains.sum()

    trial_gains, trial_costs = select(high)
    while trial_costs.sum() > budget:
        gains, costs = trial_gains, trial_costs
        low, high = high, 2 * high
        trial_gains, trial_costs = select(high)

    best = trial_gains.sum()
    for _ in range(steps):
        price = (low + high) / 2
        trial_gains, trial_costs = select(price)
        if trial_costs.sum() > budget:
            low = price
            gains, costs = trial_gains, trial_costs
        else:
            high = price
            best = max(best, trial_gains.sum())

    # Drop the least efficient requests until the lower-price allocation fits.
    served = np.flatnonzero(costs > 0)
    efficiency = gains[served] / costs[served]
    reward, used = gains.sum(), costs.sum()
    for i in served[np.argsort(efficiency, kind="stable")]:
        if used <= budget + 1e-12:
            break
        reward -= gains[i]
        used -= costs[i]
    return max(best, reward)


def main():
    rewards, energy, cached, _ = load_episodes()
    computed = np.array(
        [offline_reward(r, e, BUDGET) for r, e in zip(rewards, energy, strict=True)],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(computed, cached)
    print(f"Verified all {len(cached)} cached offline rewards.")


if __name__ == "__main__":
    main()
