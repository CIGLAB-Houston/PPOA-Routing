"""PPOA with a shared energy budget for all models in each episode.

Reward and energy arrays have shape (episodes, rounds, models). Only the
episode dimension is batched. Each decision uses the current round's inputs.
"""

import math

import numpy as np


def noise_scale(bound, epsilon, delta, depth=1):
    """Gaussian standard deviation per release or tree node."""
    if bound < 0 or epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("Require bound >= 0, epsilon > 0 and 0 < delta < 1.")
    log_delta = math.log(1 / delta)
    factor = math.sqrt(log_delta) + math.sqrt(log_delta + epsilon)
    return math.sqrt(2) * bound * math.sqrt(depth) * factor / epsilon


class EpisodeTotals:
    def __init__(self, count):
        self.reward = np.zeros(count)
        self.energy = np.zeros(count)
        self.skipped = np.zeros(count, dtype=int)
        self.rows = np.arange(count)

    def route(self, reward, energy, mu, available):
        """Choose a model, then check its cost against the private budget."""
        model = np.argmax(reward - mu[:, None] * energy, axis=1)
        required = energy[self.rows, model]
        serve = available >= required
        consumed = np.where(serve, required, 0)
        self.reward += np.where(serve, reward[self.rows, model], 0)
        self.energy += consumed
        self.skipped += ~serve
        return consumed


def ppoa_dmd(
    rewards, energy, *, seed, budget, eta, epsilon, delta, bound,
    mu_init=100, mu_max=400, gap_constant=10,
):
    """Projected dual mirror descent with noisy per-round consumption."""
    count, horizon, _ = rewards.shape
    totals = EpisodeTotals(count)
    remaining = np.full(count, budget, dtype=np.float32)
    mu = np.full(count, mu_init, dtype=np.float32)
    rho = np.float32(budget / horizon)
    sigma = noise_scale(bound, epsilon, delta)
    margin = math.sqrt(2 * math.log(2 * horizon / gap_constant))

    # Draw in episode order so each seed gives a fixed noise stream.
    rng = np.random.RandomState(seed)
    noise = rng.normal(0, sigma, (count, horizon)).astype(np.float32)
    for t in range(horizon):
        gap = np.float32(math.sqrt(t + 1) * sigma * margin)
        consumed = totals.route(rewards[:, t], energy[:, t], mu, remaining - gap)
        private_cost = consumed + noise[:, t]
        remaining -= private_cost
        mu = np.clip(mu - eta * (rho - private_cost), 0, mu_max)
    return totals


class NoisyTree:
    """One binary tree per episode, with fixed Gaussian noise at each node."""

    def __init__(self, count, depth, sigma, seed):
        self.leaves = 1 << depth
        self.depth = depth
        self.nodes = np.zeros((2 * self.leaves, count))
        for episode in range(count):
            rng = np.random.default_rng(seed + episode)
            self.nodes[1:, episode] = rng.normal(0, sigma, 2 * self.leaves - 1)

    def add(self, t, consumed):
        """Add the cost of round t (one-based) to its leaf and ancestors."""
        node = self.leaves + t - 1
        while node:
            self.nodes[node] += consumed
            node //= 2

    def prefix(self, t):
        """Sum the disjoint subtrees covering rounds 1 through t."""
        start = 0
        total = np.zeros(self.nodes.shape[1])
        for level in range(self.depth, -1, -1):
            width = 1 << level
            if t & width:
                total += self.nodes[(self.leaves + start) >> level]
                start += width
        return total


def ppoa_ftrl(
    rewards, energy, *, seed, budget, eta, epsilon, delta, bound, gap_constant=0.1,
):
    """Follow the regularized leader with tree-aggregated consumption."""
    count, horizon, _ = rewards.shape
    totals = EpisodeTotals(count)
    remaining = np.full(count, budget, dtype=np.float32)
    mu = np.zeros(count, dtype=np.float32)
    rho = float(np.float32(budget / horizon))
    depth = max(1, (horizon - 1).bit_length())
    sigma = noise_scale(bound, epsilon, delta, depth)
    margin = math.sqrt(2 * math.log(2 * horizon / gap_constant))
    tree = NoisyTree(count, depth, sigma, seed)

    for t in range(horizon):
        # For round t + 1, t.bit_length() equals ceil(log2(t + 1)).
        gap = np.float32(math.sqrt(t.bit_length()) * sigma * margin)
        consumed = totals.route(rewards[:, t], energy[:, t], mu, remaining - gap)
        tree.add(t + 1, consumed)
        private_sum = tree.prefix(t + 1)
        remaining = np.float32(budget) - private_sum.astype(np.float32)
        mu = np.maximum(0, eta * (private_sum - rho * (t + 1))).astype(np.float32)
    return totals
