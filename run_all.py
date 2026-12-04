"""Reproduce all default experiments and run their numerical checks."""

from __future__ import annotations

import subprocess
import sys

from market import ROOT


def main() -> None:
    """Run each standalone task with the current Python interpreter."""
    for script in ["task1_value_iteration.py", "task2_policy_iteration.py",
                   "task3_monte_carlo.py", "verify_results.py"]:
        subprocess.run([sys.executable, "-X", "utf8", str(ROOT / script)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
