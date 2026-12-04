"""Task 3: first-visit MC exploring starts and two on-policy epsilon-greedy runs.

Training uses sampled independent stock returns only. Exact model-based policy
evaluation is used at frozen checkpoints, as required by the assignment.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from market import (
    OUTPUT, OutcomeStream, build_market, plot_axes, save_csv, save_figure, save_json,
)
from task2_policy_iteration import TIE_TOLERANCE, policy_iteration

CHECKPOINTS = (100, 500, 2000, 10000, 30000, 60000)
TRAINING_SEEDS = (20261201, 20261202, 20261203)
TEST_SEEDS = (20261211, 20261212)
PILOT_SEED = 20261130


def sample_episode(market, choices, epsilon, rng, stream, pairs=None) -> tuple:
    """Sample one complete episode, with exploring starts iff pairs is supplied."""
    if pairs is not None:
        state, first_action = pairs[int(rng.integers(len(pairs)))]
        state, first_action = int(state), int(first_action)
    else:
        state, first_action = market.x0, None
    states, actions, rewards = [], [], []
    feasible_actions = [np.flatnonzero(row) for row in market.feasible]
    while state < market.m:
        if first_action is not None:
            action, first_action = first_action, None
        elif epsilon > 0 and rng.random() < epsilon:
            available = feasible_actions[state]
            action = int(available[int(rng.integers(len(available)))])
        else:
            action = int(choices[state])
        outcome = stream.draw()
        states.append(state)
        actions.append(action)
        rewards.append(float(market.reward[state, action, outcome]))
        state = int(market.next_state[state, action, outcome])
    return states, actions, rewards, state


def first_visit_update(q, counts, states, actions, rewards, gamma: float) -> set[int]:
    """Sample-average returns from each pair's earliest occurrence in this episode.

    Compute every discounted return backwards, then scan forwards to select the
    first visit. Updating only the first occurrence encountered while scanning
    backwards would incorrectly implement LAST-visit MC.
    """
    returns = np.empty(len(rewards))
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        returns[t] = running
    seen = set()
    for t, (state, action) in enumerate(zip(states, actions)):
        pair = (state, action)
        if pair not in seen:
            seen.add(pair)
            counts[state, action] += 1
            q[state, action] += (returns[t] - q[state, action]) / counts[state, action]
    return {state for state, _ in seen}


def improve_visited(q, choices, feasible, visited) -> None:
    """Improve visited states; retain the current action in numerical ties."""
    for state in visited:
        values = np.where(feasible[state], q[state], -np.inf)
        best = int(np.argmax(values))
        if values[best] > values[choices[state]] + TIE_TOLERANCE:
            choices[state] = best


def train(market, method: str, epsilon: float, seed: int, checkpoints: tuple,
          optimal_value: float) -> tuple:
    """Train one independent run; never use exact values to update Q or choices."""
    action_seed, return_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(action_seed)
    stream = OutcomeStream(return_seed, market.up_prob)
    choices = np.full(market.m, 2, dtype=np.int64)  # Initially R everywhere.
    q = np.zeros(market.feasible.shape)
    counts = np.zeros(market.feasible.shape, dtype=np.int64)
    pairs = np.argwhere(market.feasible) if method == "ES" else None
    snapshots, saved_choices, saved_policies = [], [], []
    total_weeks, maximum_weeks = 0, 0
    start = time.perf_counter()
    for episode in range(1, max(checkpoints) + 1):
        states, actions, rewards, _ = sample_episode(
            market, choices, epsilon, rng, stream, pairs
        )
        visited = first_visit_update(q, counts, states, actions, rewards, market.gamma)
        improve_visited(q, choices, market.feasible, visited)
        total_weeks += len(rewards)
        maximum_weeks = max(maximum_weeks, len(rewards))
        if episode in checkpoints:
            # ES uses its deterministic greedy policy; epsilon runs keep exploration.
            policy = market.epsilon_policy(choices, epsilon)
            value = market.evaluate(policy)
            snapshots.append({
                "method": method, "epsilon": epsilon, "seed": seed,
                "episodes": episode, "value_x0": float(value[market.x0]),
                "gap": float(optimal_value - value[market.x0]),
                "greedy_x0": market.names[choices[market.x0]],
            })
            saved_choices.append(choices.copy())
            saved_policies.append(policy.copy())
            print(f"  {method:7s} n={episode:6d}: gap={snapshots[-1]['gap']:.6f}, "
                  f"g(x0)={snapshots[-1]['greedy_x0']}", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUTPUT / f"training_{method}.npz", q=q, counts=counts,
        checkpoints=np.array(checkpoints), greedy=np.array(saved_choices),
        policies=np.array(saved_policies),
    )
    metadata = {
        "method": method, "epsilon": epsilon, "seed": seed,
        "episodes": max(checkpoints), "total_weeks": total_weeks,
        "mean_training_weeks": total_weeks / max(checkpoints),
        "maximum_training_weeks": maximum_weeks,
        "elapsed_seconds": time.perf_counter() - start,
        "checkpoints": snapshots, "final_choices": choices.tolist(),
        "visited_feasible_pairs": int(np.count_nonzero(counts)),
    }
    return choices, metadata


def test_policy(market, choices, epsilon: float, episodes: int, seed: int,
                name: str) -> tuple:
    """Use fresh complete episodes from x0; report raw exit data and Monte Carlo SEs."""
    action_seed, return_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(action_seed)
    stream = OutcomeStream(return_seed, market.up_prob)
    rows = []
    durations = np.empty(episodes, dtype=np.int64)
    lower = np.empty(episodes, dtype=np.bool_)
    for episode in range(episodes):
        _, _, rewards, terminal = sample_episode(market, choices, epsilon, rng, stream)
        durations[episode] = len(rewards)
        lower[episode] = terminal == market.m
        rows.append({"episode": episode + 1, "exit": "Low" if lower[episode] else "High",
                     "weeks": len(rewards)})
    fraction = float(lower.mean())
    exact = market.exit_statistics(market.epsilon_policy(choices, epsilon))
    result = {
        "policy": name, "epsilon": epsilon, "N": episodes, "seed": seed,
        "lower_fraction": fraction, "upper_fraction": 1 - fraction,
        "mean_weeks": float(durations.mean()),
        "mean_weeks_se": float(durations.std(ddof=1) / np.sqrt(episodes)),
        "exit_fraction_se": float(np.sqrt(fraction * (1 - fraction) / episodes)),
        "max_weeks": int(durations.max()), "exact_absorption_check": exact,
    }
    return result, rows


def run(episodes: int = 60000, test_episodes: int = 10000) -> dict:
    """Generate Figure 3 and Table 2 using one ES and two fixed-epsilon runs."""
    if episodes < 3 or test_episodes < 2:
        raise ValueError("Use at least 3 training episodes and 2 testing episodes.")
    market = build_market()
    benchmark = policy_iteration(market)
    checkpoints = tuple(n for n in CHECKPOINTS if n < episodes) + (episodes,)
    if len(checkpoints) < 3:
        checkpoints = tuple(sorted({1, max(2, episodes // 2), episodes}))
    pilot, _ = test_policy(market, np.full(market.m, 2, dtype=np.int64), 0,
                           1000, PILOT_SEED, "Pilot: R everywhere")
    print(f"Pilot: 1000 episodes, mean={pilot['mean_weeks']:.2f} weeks; "
          f"maximum={pilot['max_weeks']} weeks. No episode truncation.", flush=True)
    runs, choices_list, all_rows = [], [], []
    specifications = [("ES", 0.0), ("eps005", 0.05), ("eps020", 0.20)]
    for (method, epsilon), seed in zip(specifications, TRAINING_SEEDS):
        choices, metadata = train(market, method, epsilon, seed, checkpoints,
                                  benchmark["value_x0"])
        runs.append(metadata)
        choices_list.append(choices)
        all_rows.extend(metadata["checkpoints"])
    save_csv("figure3.csv", ["method", "epsilon", "seed", "episodes", "value_x0", "gap", "greedy_x0"], all_rows)
    tests = []
    for index, seed in zip((0, 2), TEST_SEEDS):
        method, epsilon = specifications[index]
        result, raw = test_policy(market, choices_list[index], epsilon, test_episodes,
                                  seed, method)
        tests.append(result)
        save_csv(f"test_{method}_episodes.csv", ["episode", "exit", "weeks"], raw)
    save_csv("table2.csv", ["policy", "epsilon", "N", "seed", "lower_fraction", "upper_fraction", "mean_weeks"],
             [{key: row[key] for key in ["policy", "epsilon", "N", "seed", "lower_fraction", "upper_fraction", "mean_weeks"]}
              for row in tests])
    result = {
        "benchmark_value_x0": benchmark["value_x0"], "initial_q": 0,
        "initial_policies": "R everywhere; epsilon runs add exploration from their first action",
        "tie_rule": "Retain current greedy action within 1e-12 of maximum; otherwise first maximizing menu index",
        "exploring_start_distribution": "Uniform over all 110 feasible state-action pairs",
        "checkpoints": list(checkpoints), "training_episodes_per_run": episodes,
        "test_episodes_per_policy": test_episodes, "pilot": pilot, "runs": runs,
        "tests": tests,
    }
    save_json("task3.json", result)
    fig, ax = plot_axes()
    for metadata, color, marker, style, label in zip(
        runs, ["#0072B2", "#D55E00", "#222222"], ["o", "s", "^"],
        ["-", "--", "-."], ["Exploring starts", r"$\varepsilon=0.05$", r"$\varepsilon=0.20$"],
    ):
        rows = metadata["checkpoints"]
        ax.plot([r["episodes"] for r in rows], [r["gap"] for r in rows],
                color=color, marker=marker, linestyle=style, linewidth=1.4,
                markersize=4, label=label)
    ax.set(xlabel="Training episodes n (log scale)", ylabel=r"$v^*(x_0)-v_{\pi_n}(x_0)$", ylim=(0, None))
    ax.set_xscale("log")
    ax.legend(frameon=False, fontsize=8, loc="best", ncol=3)
    save_figure(fig, "exploration_sensitivity")
    print("Table 2:", tests, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=60000)
    parser.add_argument("--test-episodes", type=int, default=10000)
    args = parser.parse_args()
    run(args.episodes, args.test_episodes)
