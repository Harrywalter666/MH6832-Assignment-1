"""Shared finite binomial-market MDP and exact policy evaluation.

All monetary calculations before utility evaluation use integer cents. This
avoids moving an exactly-on-grid outcome down one cell through roundoff.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
FIGURES = ROOT / "figures"
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BOOLArray = NDArray[np.bool_]


@dataclass
class Market:
    """The same market, menu, reward and transition law for all three tasks."""

    grid: IntArray
    portfolios: FloatArray
    names: tuple[str, ...]
    up_prob: FloatArray
    outcome_prob: FloatArray
    next_state: IntArray
    reward: FloatArray
    transition: FloatArray
    mean_reward: FloatArray
    feasible: BOOLArray
    alpha: float = 0.03
    gamma: float = 0.95
    lower: int = 20
    upper: int = 50
    initial: int = 25

    @property
    def m(self) -> int:
        """Number of nonterminal states."""
        return len(self.grid)

    @property
    def x0(self) -> int:
        """Index of the initial wealth state."""
        return int(np.searchsorted(self.grid, self.initial))

    def action_values(self, value: FloatArray) -> FloatArray:
        """Bellman action values; infeasible actions have value minus infinity."""
        values = self.mean_reward + self.gamma * np.einsum(
            "sak,k->sa", self.transition[:, :, : self.m], value
        )
        return np.where(self.feasible, values, -np.inf)

    def deterministic(self, choices: IntArray) -> FloatArray:
        """Convert action indices to a deterministic policy matrix."""
        policy = np.zeros(self.feasible.shape)
        policy[np.arange(self.m), choices] = 1.0
        return policy

    def epsilon_policy(self, choices: IntArray, epsilon: float) -> FloatArray:
        """Uniform exploration over all feasible actions, including the greedy one."""
        policy = epsilon * self.feasible / self.feasible.sum(axis=1, keepdims=True)
        policy[np.arange(self.m), choices] += 1.0 - epsilon
        return policy

    def evaluate(self, policy: FloatArray) -> FloatArray:
        """Solve (I - gamma P_pi) v = r_pi; terminal continuation is zero."""
        if not np.allclose(policy.sum(axis=1), 1.0, atol=1e-12):
            raise ValueError("Policy rows must sum to one.")
        if np.any(policy[~self.feasible] != 0.0) or np.any(policy < 0):
            raise ValueError("Policy puts mass on an infeasible action.")
        rewards = np.sum(policy * self.mean_reward, axis=1)
        transition = np.einsum("sa,sak->sk", policy, self.transition[:, :, : self.m])
        return np.linalg.solve(np.eye(self.m) - self.gamma * transition, rewards)

    def exit_statistics(self, policy: FloatArray) -> dict[str, float]:
        """Exact absorption probabilities and expected duration, used for validation."""
        transition = np.einsum("sa,sak->sk", policy, self.transition)
        matrix = np.eye(self.m) - transition[:, : self.m]
        rhs = np.column_stack((transition[:, self.m :], np.ones(self.m)))
        values = np.linalg.solve(matrix, rhs)[self.x0]
        return dict(lower=float(values[0]), upper=float(values[1]), weeks=float(values[2]))


def build_market() -> Market:
    """Enumerate all 2^10 independent weekly stock outcomes exactly."""
    grid = np.arange(20, 50, dtype=np.int64)
    # S: diversified $20; M: two-stock $20; R: stock-10 $20;
    # B: diversified $40; F: stock-10 $40. Uninvested cash earns zero.
    portfolios = np.array(
        [[2] * 10, [0] * 8 + [10, 10], [0] * 9 + [20],
         [4] * 10, [0] * 9 + [40]], dtype=np.float64
    )
    probabilities = 0.40 + 0.02 * np.arange(10)
    bits = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(np.int64)
    outcome_prob = np.prod(np.where(bits, probabilities, 1 - probabilities), axis=1)
    # Stock returns +20% / -10%; multiplying whole dollars by +20/-10
    # gives a profit in cents, exactly represented by integers.
    profits_cents = portfolios.astype(np.int64) @ (30 * bits - 10).T
    wealth_cents = 100 * grid[:, None, None] + profits_cents[None, :, :]
    following = np.searchsorted(100 * grid, wealth_cents, side="right") - 1
    following = np.where(wealth_cents < 2000, len(grid), following)
    following = np.where(wealth_cents >= 5000, len(grid) + 1, following).astype(np.int64)
    reward = -np.expm1(-0.03 * wealth_cents / 100)
    transition = np.zeros((len(grid), len(portfolios), len(grid) + 2))
    for state in range(len(grid)):
        for action in range(len(portfolios)):
            transition[state, action] = np.bincount(
                following[state, action], weights=outcome_prob, minlength=len(grid) + 2
            )
    return Market(
        grid, portfolios, ("S", "M", "R", "B", "F"), probabilities,
        outcome_prob, following, reward, transition,
        np.einsum("sao,o->sa", reward, outcome_prob),
        portfolios.sum(axis=1)[None, :] <= grid[:, None],
    )


class OutcomeStream:
    """Batch-sample independent Bernoulli stock returns without using model values."""

    def __init__(self, seed: np.random.SeedSequence, up_prob: FloatArray) -> None:
        self.rng = np.random.default_rng(seed)
        self.up_prob = up_prob
        self.buffer = np.empty(0, dtype=np.int64)
        self.index = 0

    def draw(self) -> int:
        """Return the bit index of the next independently sampled weekly outcome."""
        if self.index == len(self.buffer):
            up = self.rng.random((4096, len(self.up_prob))) < self.up_prob
            self.buffer = up.astype(np.int64) @ (1 << np.arange(len(self.up_prob)))
            self.index = 0
        outcome = int(self.buffer[self.index])
        self.index += 1
        return outcome


def save_json(filename: str, data: dict) -> None:
    """Write human-readable results without nonstandard NaN/Infinity literals."""
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / filename).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(filename: str, fields: list[str], rows: list[dict]) -> None:
    """Write underlying data for figures and tables."""
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_axes() -> tuple:
    """Create axes sized for the provided two-page report."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(6.4, 1.7), layout="constrained")
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Export the same unsmoothed figure as a vector PDF and a 200-dpi PNG."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.pdf", facecolor="white")
    fig.savefig(FIGURES / f"{stem}.png", dpi=200, facecolor="white")
    plt.close(fig)


def market_summary(market: Market) -> dict:
    """Record all market parameters and mean-variance calculations."""
    mean = 0.3 * market.up_prob - 0.1
    variance = 0.09 * market.up_prob * (1 - market.up_prob)
    return {
        "stocks": 10, "initial_prices": [100] * 10,
        "up_returns": [0.2] * 10, "down_returns": [-0.1] * 10,
        "up_probabilities": market.up_prob.tolist(), "grid": market.grid.tolist(),
        "L": market.lower, "x0": market.initial, "H": market.upper,
        "alpha": market.alpha, "gamma": market.gamma,
        "portfolios": {name: {"dollars": a.tolist(), "cost": float(a.sum()),
                               "mean_profit": float(a @ mean),
                               "profit_variance": float(a**2 @ variance)}
                       for name, a in zip(market.names, market.portfolios)},
        "projection": "floor to grid; below L -> Low; at or above H -> High",
        "reward": "1-exp(-alpha*Y), including the last trade, before projection",
    }
