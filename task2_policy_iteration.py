"""Task 2: exact policy evaluation and policy improvement with tie retention."""

from __future__ import annotations

import numpy as np

from market import build_market, plot_axes, save_csv, save_figure, save_json

TIE_TOLERANCE = 1e-12


def policy_iteration(market) -> dict:
    """Start with R everywhere; solve policy values and retain current actions in ties."""
    choices = np.full(market.m, 2, dtype=np.int64)
    policies = []
    histories = []
    residuals = []
    for _ in range(1000):
        value = market.evaluate(market.deterministic(choices))
        policies.append(choices.tolist())
        histories.append(float(value[market.x0]))
        action_values = market.action_values(value)
        residuals.append(float(np.max(np.abs(action_values[np.arange(market.m), choices] - value))))
        best = np.argmax(action_values, axis=1)
        current = action_values[np.arange(market.m), choices]
        improved = np.where(action_values.max(axis=1) > current + TIE_TOLERANCE, best, choices)
        if np.array_equal(improved, choices):
            break
        choices = improved
    else:
        raise RuntimeError("Policy iteration failed to stabilize.")
    result = {
        "initial_policy": "R at every nonterminal state",
        "evaluation": "numpy.linalg.solve(I - gamma*P_pi, r_pi)",
        "tie_tolerance": TIE_TOLERANCE, "evaluation_residuals": residuals,
        "rounds": len(histories) - 1, "history_x0": histories,
        "policies": policies, "value": value.tolist(),
        "value_x0": float(value[market.x0]), "greedy": choices.tolist(),
        "greedy_x0": market.names[choices[market.x0]],
        "bellman_residual": float(np.max(np.abs(action_values.max(axis=1) - value))),
    }
    # Recompute Task 1 in memory: this task runs independently of saved files.
    from task1_value_iteration import value_iteration

    vi = value_iteration(market)
    result["max_value_difference_from_task1"] = float(np.max(np.abs(value - vi["value"])))
    differing = np.flatnonzero(choices != vi["greedy"])
    result["differing_choice_wealths"] = market.grid[differing].tolist()
    result["differing_choice_action_gaps"] = [
        float(action_values[s, choices[s]] - action_values[s, vi["greedy"][s]])
        for s in differing
    ]
    return result


def run() -> dict:
    """Generate Figure 2, Table 1 and the optimal-value benchmark."""
    market = build_market()
    result = policy_iteration(market)
    save_json("task2.json", result)
    save_csv("figure2.csv", ["policy_round", "value_x0"],
             [{"policy_round": j, "value_x0": v} for j, v in enumerate(result["history_x0"])])
    rows = []
    for wealth in [20, 24, 25, 40, 49]:
        state = int(np.searchsorted(market.grid, wealth))
        rows.append({"wealth": wealth, "initial": market.names[result["policies"][0][state]],
                     "first_improvement": market.names[result["policies"][1][state]],
                     "final": market.names[result["greedy"][state]]})
    save_csv("table1.csv", ["wealth", "initial", "first_improvement", "final"], rows)
    fig, ax = plot_axes()
    ax.plot(np.arange(len(result["history_x0"])), result["history_x0"],
            marker="o", color="#0072B2", linewidth=1.8)
    ax.set(xlabel="Policy round j (j = 0 is the initial policy)", ylabel=r"$v_{\pi_j}(x_0)$")
    ax.set_xticks(np.arange(len(result["history_x0"])))
    save_figure(fig, "policy_iteration")
    print(f"Task 2: {result['rounds']} improvements; v*(x0)={result['value_x0']:.10f}; "
          f"max VI difference={result['max_value_difference_from_task1']:.2e}", flush=True)
    return result


if __name__ == "__main__":
    run()
