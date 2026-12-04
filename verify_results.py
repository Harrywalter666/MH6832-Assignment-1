"""Independent numerical checks of market semantics, MC updates and saved results."""

from __future__ import annotations

import json
import unittest

import numpy as np

from market import OUTPUT, build_market, save_json
from task1_value_iteration import value_iteration
from task2_policy_iteration import policy_iteration
from task3_monte_carlo import first_visit_update, improve_visited, sample_episode


class MathematicalChecks(unittest.TestCase):
    """Checks target common algorithm mistakes rather than plotting internals."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.market = build_market()

    def test_market_constraints_and_mean_variance(self) -> None:
        m = self.market
        self.assertEqual(len(np.unique(m.up_prob)), 10)
        self.assertTrue(np.all((m.up_prob > 0) & (m.up_prob < 1)))
        self.assertEqual(int(m.feasible.sum()), 110)
        self.assertTrue(np.all(m.feasible.any(axis=1)))
        self.assertTrue(np.all(m.portfolios >= 0))
        self.assertTrue(np.all(m.portfolios.sum(axis=1) > 0))
        # Independent formulas from Bernoulli variance and dollar allocations.
        means = m.portfolios @ (0.3 * m.up_prob - 0.1)
        variances = m.portfolios**2 @ (0.09 * m.up_prob * (1 - m.up_prob))
        self.assertGreater(means[2], means[0])
        self.assertGreater(variances[2], variances[0])
        self.assertAlmostEqual(float(means[0]), 0.94)
        self.assertAlmostEqual(float(variances[0]), 0.88776)

    def test_full_outcome_probabilities_and_transition_rows(self) -> None:
        m = self.market
        self.assertAlmostEqual(float(m.outcome_prob.sum()), 1, places=14)
        self.assertTrue(np.all(m.outcome_prob > 0))
        np.testing.assert_allclose(m.transition.sum(axis=2), 1, atol=2e-14)
        # Outcome 0 is all-down; outcome 1023 is all-up.
        self.assertAlmostEqual(m.outcome_prob[0], float(np.prod(1 - m.up_prob)))
        self.assertAlmostEqual(m.outcome_prob[-1], float(np.prod(m.up_prob)))

    def test_unprojected_reward_and_floor_and_no_residual_cash(self) -> None:
        m = self.market
        state = 25 - m.lower
        # S, exactly one up: profit is -1.4, so Y=23.60 and next budget=23.
        self.assertEqual(m.next_state[state, 0, 1], 23 - m.lower)
        self.assertAlmostEqual(m.reward[state, 0, 1], 1 - np.exp(-0.03 * 23.6))
        next_index = m.next_state[state, 0, 1]
        # The following all-down week starts from $23, not $23.60.
        self.assertEqual(m.next_state[next_index, 0, 0], 21 - m.lower)

    def test_terminal_reward_and_upper_boundary_and_reachability(self) -> None:
        m = self.market
        self.assertEqual(m.next_state[0, 0, 0], m.m)
        self.assertAlmostEqual(m.reward[0, 0, 0], 1 - np.exp(-0.03 * 18))
        self.assertEqual(m.next_state[46 - m.lower, 0, 1023], m.m + 1)
        self.assertAlmostEqual(m.reward[46 - m.lower, 0, 1023], 1 - np.exp(-0.03 * 50))
        # Under R, seven consecutive stock-10 up returns take 25 to 53.
        state = m.x0
        for _ in range(7):
            state = int(m.next_state[state, 2, 512])
        self.assertEqual(state, m.m + 1)
        self.assertGreater(m.up_prob[-1] ** 7, 0)

    def test_all_down_forces_exit_under_any_feasible_action(self) -> None:
        m = self.market
        for state, action in np.argwhere(m.feasible):
            target = m.next_state[state, action, 0]
            self.assertTrue(target == m.m or target < state)

    def test_first_visit_means_first_occurrence_not_last(self) -> None:
        q = np.zeros((3, 2))
        counts = np.zeros((3, 2), dtype=np.int64)
        visited = first_visit_update(q, counts, [0, 1, 0], [0, 1, 0], [1, 2, 3], 0.5)
        self.assertEqual(q[0, 0], 2.75)  # 1 + .5*2 + .25*3, not 3.
        self.assertEqual(q[1, 1], 3.5)
        self.assertEqual(counts[0, 0], 1)
        self.assertEqual(visited, {0, 1})
        first_visit_update(q, counts, [0], [0], [5], 0.5)
        self.assertEqual(q[0, 0], (2.75 + 5) / 2)
        self.assertEqual(counts[0, 0], 2)

    def test_ties_and_unvisited_states_keep_previous_choice(self) -> None:
        q = np.array([[2., 2., 1.], [3., 1., 0.]])
        choices = np.array([1, 1], dtype=np.int64)
        improve_visited(q, choices, np.ones((2, 3), dtype=bool), {0})
        np.testing.assert_array_equal(choices, [1, 1])
        improve_visited(q, choices, np.ones((2, 3), dtype=bool), {1})
        np.testing.assert_array_equal(choices, [1, 0])

    def test_epsilon_greedy_includes_greedy_in_uniform_part(self) -> None:
        m = self.market
        choices = np.zeros(m.m, dtype=np.int64)
        policy = m.epsilon_policy(choices, 0.2)
        self.assertAlmostEqual(policy[m.x0, 0], 0.8 + 0.2 / 3)
        self.assertAlmostEqual(policy[m.x0, 1], 0.2 / 3)
        self.assertEqual(policy[m.x0, 3], 0)
        np.testing.assert_allclose(policy.sum(axis=1), 1)

    def test_complete_episode_includes_exit_trade(self) -> None:
        class AllDown:
            def draw(self) -> int:
                return 0

        m = self.market
        states, _, rewards, terminal = sample_episode(
            m, np.zeros(m.m, dtype=np.int64), 0, np.random.default_rng(0), AllDown()
        )
        self.assertEqual([m.grid[s] for s in states], [25, 23, 21])
        self.assertEqual(len(rewards), 3)
        self.assertEqual(terminal, m.m)
        self.assertAlmostEqual(rewards[-1], 1 - np.exp(-0.03 * 19))

    def test_value_policy_agreement_and_bellman_certificate(self) -> None:
        m = self.market
        vi, pi = value_iteration(m), policy_iteration(m)
        error = np.max(np.abs(np.array(vi["value"]) - pi["value"]))
        self.assertLess(error, 1e-8)
        self.assertLessEqual(error, vi["error_bound"] + 1e-12)
        self.assertLess(pi["bellman_residual"], 1e-11)
        self.assertLess(max(pi["evaluation_residuals"]), 1e-11)
        self.assertTrue(np.all(np.diff(vi["history_x0"]) >= -1e-12))
        self.assertTrue(np.all(np.diff(pi["history_x0"]) >= -1e-12))

    def test_saved_checkpoints_preserve_the_actual_policy(self) -> None:
        m = self.market
        task3 = json.loads((OUTPUT / "task3.json").read_text(encoding="utf-8"))
        optimal = policy_iteration(m)["value_x0"]
        for run in task3["runs"]:
            with np.load(OUTPUT / f"training_{run['method']}.npz") as saved:
                self.assertEqual(len(saved["policies"]), len(run["checkpoints"]))
                for checkpoint, choices, policy in zip(run["checkpoints"], saved["greedy"], saved["policies"]):
                    np.testing.assert_allclose(policy, m.epsilon_policy(choices, run["epsilon"]))
                    value = m.evaluate(policy)[m.x0]
                    self.assertAlmostEqual(value, checkpoint["value_x0"], places=11)
                    self.assertAlmostEqual(optimal - value, checkpoint["gap"], places=11)
                    self.assertGreaterEqual(checkpoint["gap"], -1e-10)
                if run["method"] == "ES":
                    self.assertTrue(np.all(saved["counts"][m.feasible] > 0))

    def test_fresh_simulations_match_exact_absorption_statistics(self) -> None:
        task3 = json.loads((OUTPUT / "task3.json").read_text(encoding="utf-8"))
        for test in task3["tests"]:
            exact = test["exact_absorption_check"]
            self.assertAlmostEqual(test["lower_fraction"] + test["upper_fraction"], 1)
            self.assertAlmostEqual(exact["lower"] + exact["upper"], 1, places=10)
            self.assertLess(abs(test["mean_weeks"] - exact["weeks"]), 5 * test["mean_weeks_se"])
            se = np.sqrt(exact["lower"] * exact["upper"] / test["N"])
            self.assertLess(abs(test["lower_fraction"] - exact["lower"]), 5 * se + 1 / test["N"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MathematicalChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    save_json("verification.json", {"checks": result.testsRun,
                                   "failures": len(result.failures),
                                   "errors": len(result.errors),
                                   "passed": result.wasSuccessful()})
    raise SystemExit(0 if result.wasSuccessful() else 1)
