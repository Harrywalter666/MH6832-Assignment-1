"""Task 1: synchronous value iteration under the enumerated market law."""

from __future__ import annotations

import numpy as np

from market import build_market, market_summary, plot_axes, save_csv, save_figure, save_json

TOLERANCE = 1e-10


def value_iteration(market, tolerance: float = TOLERANCE) -> dict:
    """Start at zero, update every state from the old vector, and stop by sup norm."""
    value = np.zeros(market.m)
    history = [float(value[market.x0])]
    for sweep in range(1, 100_001):
        updated = market.action_values(value).max(axis=1)
        delta = float(np.max(np.abs(updated - value)))
        value = updated
        history.append(float(value[market.x0]))
        if delta <= tolerance:
            break
    else:
        raise RuntimeError("Value iteration did not meet the requested tolerance.")
    greedy = np.argmax(market.action_values(value), axis=1)
    residual = float(np.max(np.abs(market.action_values(value).max(axis=1) - value)))
    return {
        "tolerance": tolerance, "sweeps": sweep, "last_update": delta,
        "bellman_residual": residual,
        "error_bound": residual / (1 - market.gamma),
        "value_x0": float(value[market.x0]), "value": value.tolist(),
        "greedy": greedy.tolist(), "greedy_x0": market.names[greedy[market.x0]],
        "history_x0": history,
    }


def run() -> dict:
    """Generate Figure 1, its source data and the market specification."""
    market = build_market()
    result = value_iteration(market)
    save_json("market.json", market_summary(market))
    save_json("task1.json", result)
    save_csv("figure1.csv", ["sweep", "value_x0"],
             [{"sweep": k, "value_x0": v} for k, v in enumerate(result["history_x0"])])
    fig, ax = plot_axes()
    ax.plot(np.arange(result["sweeps"] + 1), result["history_x0"], color="#0072B2", linewidth=1.8)
    ax.set(xlabel="Value-iteration sweep k", ylabel=r"$v_k(x_0)$", ylim=(0, None))
    save_figure(fig, "value_iteration")
    print(f"Task 1: {result['sweeps']} sweeps; v(x0)={result['value_x0']:.10f}; "
          f"portfolio={result['greedy_x0']}; residual={result['bellman_residual']:.2e}", flush=True)
    return result


if __name__ == "__main__":
    run()
