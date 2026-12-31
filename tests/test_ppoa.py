"""Check the vectorized algorithms against direct per-round implementations."""

import math
import unittest

import numpy as np

from Utils.algorithms import NoisyTree, noise_scale, ppoa_dmd, ppoa_ftrl
from Utils.offline import offline_reward


EPISODES, HORIZON, MODELS = 3, 300, 4
SETTINGS = dict(budget=0.6, eta=500, epsilon=10, delta=0.01, bound=0.01)


def make_problem():
    rng = np.random.default_rng(0)
    shape = (EPISODES, HORIZON, MODELS)
    rewards = rng.uniform(0, 1, shape).astype(np.float32)
    energy = rng.uniform(0.001, 0.01, shape).astype(np.float32)
    return rewards, energy


def choose(reward, energy, mu, available):
    """Return the reward and cost of the chosen model, or zeros for a skip."""
    k = int(np.argmax(reward - mu * energy))
    if energy[k] <= available:
        return float(reward[k]), float(energy[k])
    return 0.0, 0.0


def reference_dmd(rewards, energy, noise, sigma, zeta, mu_max=400):
    budget, eta = SETTINGS["budget"], SETTINGS["eta"]
    rho = budget / HORIZON
    remaining, mu, reward, used = budget, 100.0, 0.0, 0.0
    for t in range(1, HORIZON + 1):
        gap = sigma * math.sqrt(2 * t * math.log(2 * HORIZON / zeta))
        gain, cost = choose(rewards[t - 1], energy[t - 1], mu, remaining - gap)
        reward += gain
        used += cost
        private = cost + noise[t - 1]
        remaining -= private
        mu = min(mu_max, max(0.0, mu - eta * (rho - private)))
    return reward, used


def reference_ftrl(rewards, energy, noise, sigma, zeta, depth):
    """Here noise[i] belongs to node i + 1 in heap order, with the root at 1."""
    budget, eta = SETTINGS["budget"], SETTINGS["eta"]
    rho = budget / HORIZON
    remaining, mu, reward, used = budget, 0.0, 0.0, 0.0
    for t in range(1, HORIZON + 1):
        log_t = math.ceil(math.log2(t))
        gap = sigma * math.sqrt(2 * log_t * math.log(2 * HORIZON / zeta))
        gain, cost = choose(rewards[t - 1], energy[t - 1], mu, remaining - gap)
        reward += gain
        used += cost
        # Split rounds 1..t into dyadic intervals and add one noise per interval.
        end, total = t, used
        while end:
            width = end & -end
            total += noise[(1 << depth) // width + (end - width) // width - 1]
            end -= width
        remaining = budget - total
        mu = max(0.0, eta * (total - rho * t))
    return reward, used


class AlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.rewards, self.energy = make_problem()

    def check(self, totals, expected):
        for i, (reward, used) in enumerate(expected):
            self.assertAlmostEqual(totals.reward[i], reward, places=3)
            self.assertAlmostEqual(totals.energy[i], used, places=5)
        self.assertTrue(np.all(totals.reward > 0))
        self.assertTrue(np.all(totals.skipped < HORIZON))

    def test_dmd_matches_reference(self):
        sigma = noise_scale(0.01, 10, 0.01)
        noise = np.random.RandomState(7).normal(0, sigma, (EPISODES, HORIZON))
        self.check(
            ppoa_dmd(self.rewards, self.energy, seed=7, **SETTINGS),
            [reference_dmd(r, e, n, sigma, 10)
             for r, e, n in zip(self.rewards, self.energy, noise)],
        )

    def test_dmd_caps_the_dual_price(self):
        sigma = noise_scale(0.01, 10, 0.01)
        noise = np.random.RandomState(7).normal(0, sigma, (EPISODES, HORIZON))
        capped = ppoa_dmd(self.rewards, self.energy, seed=7, mu_max=100, **SETTINGS)
        uncapped = ppoa_dmd(self.rewards, self.energy, seed=7, mu_max=np.inf, **SETTINGS)
        self.assertFalse(np.allclose(capped.reward, uncapped.reward))
        self.check(capped, [
            reference_dmd(r, e, n, sigma, 10, mu_max=100)
            for r, e, n in zip(self.rewards, self.energy, noise)
        ])

    def test_ftrl_matches_reference(self):
        depth = math.ceil(math.log2(HORIZON))
        sigma = noise_scale(0.01, 10, 0.01, depth)
        expected = []
        for i in range(EPISODES):
            noise = np.random.default_rng(7 + i).normal(0, sigma, 2 ** (depth + 1) - 1)
            expected.append(
                reference_ftrl(self.rewards[i], self.energy[i], noise, sigma, 0.1, depth)
            )
        self.check(ppoa_ftrl(self.rewards, self.energy, seed=7, **SETTINGS), expected)

    def test_budget_holds_without_noise(self):
        settings = {**SETTINGS, "bound": 0}
        for run in (ppoa_dmd, ppoa_ftrl):
            with self.subTest(run=run.__name__):
                totals = run(self.rewards, self.energy, seed=0, **settings)
                self.assertTrue(np.all(totals.energy <= SETTINGS["budget"] + 1e-5))


class NoiseTests(unittest.TestCase):
    def test_noise_scale_gives_target_epsilon(self):
        # The proof of Theorem 5 gives epsilon = r + 2 sqrt(r ln(1/delta)).
        for epsilon, delta in ((0.5, 1e-3), (2, 1e-4), (10, 1e-2)):
            r = 2 * 0.01**2 / noise_scale(0.01, epsilon, delta) ** 2
            self.assertAlmostEqual(r + 2 * math.sqrt(r * math.log(1 / delta)), epsilon)

    def test_invalid_privacy_parameters(self):
        for epsilon, delta in ((0, 0.01), (-1, 0.01), (1, 0), (1, 1)):
            with self.assertRaises(ValueError):
                noise_scale(0.01, epsilon, delta)

    def test_tree_prefix_sums(self):
        tree = NoisyTree(count=2, depth=3, sigma=0, seed=42)
        costs = np.arange(16).reshape(8, 2)
        for t, cost in enumerate(costs, start=1):
            tree.add(t, cost)
            np.testing.assert_array_equal(tree.prefix(t), costs[:t].sum(axis=0))

    def test_tree_reuses_node_noise(self):
        tree = NoisyTree(count=1, depth=3, sigma=1, seed=42)
        tree.nodes[1:, 0] = np.arange(1, 16)
        self.assertEqual(tree.prefix(4)[0], 2)
        self.assertEqual(tree.prefix(7)[0], 2 + 6 + 14)
        self.assertEqual(tree.prefix(8)[0], 1)


class OfflineTests(unittest.TestCase):
    def test_offline_budget(self):
        rewards = np.array([[0.8], [0.5]])
        energy = np.array([[1.0], [1.0]])
        self.assertAlmostEqual(offline_reward(rewards, energy, budget=1), 0.8)
        self.assertAlmostEqual(offline_reward(rewards, energy, budget=2), 1.3)


if __name__ == "__main__":
    unittest.main()
