# MH6832 Assignment 1: Portfolio optimization in a binomial market

**Student:** Wu Mengze  
**Matriculation number:** G2603198C

This repository implements all three tasks in the assignment brief. It uses a
synthetic, finite, time-homogeneous market shared by value iteration, policy
iteration and first-visit Monte Carlo control. No external financial data,
credentials or network connection are needed to run the experiments.

## 1. Setup

Use **Python 3.11 or later**. The direct dependencies are pinned in
`requirements.txt`: NumPy 2.3.3 and Matplotlib 3.10.7. Matplotlib uses the
noninteractive Agg backend; no desktop display is needed. SciPy and a GPU are
not required. Install from this repository directory:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then use `.venv\Scripts\python.exe` in place of `python` in the commands below.
Alternatively activate the environment first. On macOS/Linux, the corresponding
executable is `.venv/bin/python`.

## 2. Exact reproduction commands

Run these commands from the directory containing this README. Every script
resolves output paths relative to its own location. Default runs overwrite their
generated outputs, including raw checkpoint and test data, with the same seeded
experiment. The original assignment brief and blank template are never changed.

### Task 1: value iteration / Figure 1

```powershell
python task1_value_iteration.py
```

- Outputs `figures/value_iteration.pdf` and `.png`: Figure 1.
- Saves the plotted values to `results/figure1.csv`.
- Saves the complete value vector, greedy actions, tolerance, stopping delta and
  Bellman residual to `results/task1.json`; market parameters go to `results/market.json`.
- Expected result: **181 sweeps**, `v(x0) = 11.1840571844`, greedy portfolio **S**.

### Task 2: policy iteration / Figure 2 and Table 1

```powershell
python task2_policy_iteration.py
```

- Outputs `figures/policy_iteration.pdf` and `.png`: Figure 2.
- Saves `results/figure2.csv` and `results/table1.csv`.
- Saves all policy rounds and the converged value benchmark in `results/task2.json`.
- Expected values at policy rounds 0--3:
  `6.5862914368, 10.9222196588, 11.1834439583, 11.1840571848`.
- Expected maximum absolute value difference from Task 1 across all wealth
  states: about `5.71e-10`, below the stated comparison accuracy `1e-8`.
  The final choices agree at every state.
- This script works independently of saved Task 1 outputs: it recomputes the
  value-iteration comparison in memory.

Expected Table 1:

The report displays wealth 20, 25 and 49; the full CSV also includes 24 and 40.

| Wealth | Initial | First improvement | Final |
|---:|:---:|:---:|:---:|
| 20 | R | M | M |
| 24 | R | M | M |
| 25 | R | S | S |
| 40 | R | S | S |
| 49 | R | F | F |

### Task 3: first-visit MC control / Figure 3 and Table 2

```powershell
python task3_monte_carlo.py
```

- Trains three independent policies: exploring starts (ES), on-policy
  epsilon-greedy with epsilon `0.05`, and on-policy epsilon-greedy with epsilon `0.20`.
- Uses **60,000 complete training episodes per run** and checkpoints at
  `100, 500, 2000, 10000, 30000, 60000` episodes.
- Outputs `figures/exploration_sensitivity.pdf` and `.png`: Figure 3.
- Saves the plotted exact policy values and gaps to `results/figure3.csv`.
- Saves final Q estimates, first-visit counts, and the greedy and actual policy
  matrices at every checkpoint to `results/training_ES.npz`,
  `results/training_eps005.npz`, and `results/training_eps020.npz`.
- Saves Table 2 to `results/table2.csv`. It uses **10,000 fresh complete test
  episodes per policy**, starting from `x0`, for the ES final greedy policy and
  the final epsilon `0.20` policy with exploration retained.
- Saves individual test exits and durations to `results/test_ES_episodes.csv`
  and `results/test_eps020_episodes.csv`.
- Saves settings, checkpoint summaries, training durations, test standard
  errors and exact absorption checks to `results/task3.json`.
- This task recomputes its Task 2 benchmark in memory, so it can also be run
  directly without existing Task 1 or Task 2 results.

Expected final gaps, in ES / epsilon 0.05 / epsilon 0.20 order:
**0.387861 / 0.438839 / 0.867046**. These are exact values of the frozen learned
policies under the model, not estimates based on training rewards.

Expected Table 2:

| Policy | Lower exit fraction | Upper exit fraction | Mean weeks |
|---|---:|---:|---:|
| ES final greedy | 0.0034 | 0.9966 | 40.2689 |
| epsilon 0.20 final policy | 0.0053 | 0.9947 | 37.8141 |

The checkpoint curves are single seeded runs. They are not smoothed or averaged
over selected seeds. Individual MC learning curves need not be monotone.

The full default experiment took approximately half a minute on the development
machine; time depends on the CPU and Python installation. Every simulated episode
continues to exit; there is no artificial maximum length or partial-return update.

### Numerical and algorithmic checks

After running the three tasks:

```powershell
python verify_results.py
```

Expected: **12 checks pass**. The checks cover the market constraints, outcome
probabilities, pre-projection reward, floor projection without residual cash,
terminal reward, upper reachability, all-down exit, an explicit repeated-pair
first-visit example, tie handling, unvisited states, epsilon probabilities,
Bellman certificates, frozen checkpoint policies and independent simulated exit
statistics versus exact absorption calculations. The summary is saved to
`results/verification.json`.

### One command for all experiments

```powershell
python run_all.py
```

This runs all three tasks and verifies their results. It does not edit or compile
the report source or PDF, and does not require a LaTeX installation.

## 3. Compile the PDF report

The included **`MH6832_Report_Wu_Mengze.pdf`** is the compiled two-page report.
The source is **`MH6832_Report_Wu_Mengze.tex`**. Edit this LaTeX file directly
when revising the report. It follows the provided template's A4 paper, 10pt text,
0.88-inch margins, packages and heading macro. Experiment scripts update only
their figures and result files; any corresponding report text or numerical
changes must be incorporated explicitly in the LaTeX source.

To compile the current source with **Tectonic** installed on PATH:

```powershell
tectonic --untrusted MH6832_Report_Wu_Mengze.tex
```

Tectonic may download its TeX resource bundle on its first compilation.
Alternatively, with **pdfLaTeX** installed, run the following twice from this directory:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error MH6832_Report_Wu_Mengze.tex
```

For Overleaf, upload `MH6832_Report_Wu_Mengze.tex` and the complete `figures`
directory, select that source as the main document, and compile with pdfLaTeX.
LaTeX is not required to reproduce the figures or numerical tables.

## 4. Shared market and implementation details

All dollar allocations are **amounts**, not portfolio weights. There are ten
stocks with initial prices 100, up returns `+0.20`, down returns `-0.10`, and
pairwise distinct up probabilities `0.40, 0.42, ..., 0.58`. Outcomes are independent
across stocks and weeks, with constant parameters.

- `L=20`, `x0=25`, `H=50`; grid `20,21,...,49`; absorbing states Low and High.
- Utility `U(Y)=1-exp(-0.03*Y)`; weekly discount `gamma=0.95`.
- Portfolio S: 2 dollars in each stock, total cost 20.
- Portfolio M: 10 dollars in stock 9 and 10 in stock 10, total cost 20.
- Portfolio R: 20 dollars in stock 10, total cost 20.
- Portfolio B: 4 dollars in each stock, total cost 40.
- Portfolio F: 40 dollars in stock 10, total cost 40.
- Only actions whose total cost is no more than current wealth are available.
  There are 110 feasible state-action pairs. No zero-investment action is offered.
- Under R, seven consecutive stock-10 up weeks take wealth from 25 to 53, so the
  upper terminal state is reachable with probability at least `0.58^7`.
- At x0, R has higher expected profit and variance than S: `(1.48, 8.7696)`
  versus `(0.94, 0.88776)`, where variance is in squared dollars.

`market.py` is the shared implementation. It enumerates all 1,024 weekly outcomes
to build exact immediate reward and transition arrays. Monetary increments and
grid comparisons use integer cents; utility uses the original pre-projection Y.
Nonterminal Y is projected down to the largest grid value no greater than Y,
and that projected amount is the entire next budget. Uninvested cash earns no
interest. Both terminal states have zero continuation value, but the exit trade
still earns its utility reward. Utility rewards are not added to wealth.

Task 1 uses synchronous Bellman sweeps from zero, stopping when the sup-norm
update is at most `1e-10`. Its residual-based value error certificate is
`Bellman residual/(1-gamma)`.

Task 2 starts with R everywhere and solves `(I-gamma*P_pi)v=r_pi` at each
evaluation. It retains the current action when its value is within `1e-12` of
the maximum. Otherwise it chooses the first maximum in menu order S,M,R,B,F.
The largest observed policy-evaluation residual is below `4e-15`.

Task 3 uses its own zero-initialized Q and R initial greedy choices for each run.
Returns are discounted backwards, then the trajectory is scanned **forwards**
to update only the earliest occurrence of each `(state,action)` in that episode.
Only visited states are improved, after all Q updates. The MC tie rule is the
same as above; unvisited states retain their existing choices. The policy remains
fixed throughout each episode.

ES selects its initial pair uniformly over all 110 feasible pairs; after the
first action it follows the current deterministic policy. Each epsilon run
starts at x0 and uses `(1-epsilon)*I[a=greedy]+epsilon/number_of_feasible_actions`
from its first action. The uniform part includes the greedy action.

Training samples independent Bernoulli stock outcomes using NumPy Generator;
the sampled outcome indexes the deterministic reward/next-state lookup table.
No expected rewards, exact Q values, policy-iteration choices, or checkpoint
evaluations are used to train the MC policies. The known law is used only for
the required benchmark and frozen-policy evaluation. ES is evaluated as a
deterministic greedy policy; epsilon runs retain their actual stochastic policy.

## 5. Seeds and episode budgets

| Experiment | Root seed | Episodes | Initial distribution |
|---|---:|---:|---|
| Pilot, R everywhere | 20261130 | 1,000 | x0 |
| ES training | 20261201 | 60,000 | Uniform feasible state-action pairs |
| epsilon 0.05 training | 20261202 | 60,000 | x0 |
| epsilon 0.20 training | 20261203 | 60,000 | x0 |
| ES final test | 20261211 | 10,000 | x0 |
| epsilon 0.20 final test | 20261212 | 10,000 | x0 |

Each root seed uses `SeedSequence(seed).spawn(2)`: child 0 controls actions and
starts, child 1 controls independent stock outcomes. The outcome stream samples
4,096 weekly vectors at a time. The pilot mean/max durations are 15.26/52 weeks;
the longest observed training episode is 145 weeks. Batch generation does not
truncate episodes or reuse stock outcomes across independent runs.

The two exact final-policy expected durations are approximately 40.2274 and
37.6332 weeks, consistent with the fresh simulation means. Monte Carlo SEs of
the simulated mean durations are about 0.1355 and 0.1363 weeks. These exact
statistics are additional checks, not replacements for the required simulations.
Small last-digit differences in solved values across platforms are harmless;
use `1e-8` for deterministic value comparisons and the pinned versions for the
published seeded MC curves. PDFs contain metadata and need not be byte-identical.

## 6. Files and submission

- `task1_value_iteration.py`, `task2_policy_iteration.py`,
  `task3_monte_carlo.py`: the three required task code files.
- `market.py`: required shared market, plotting and evaluation code.
- `requirements.txt`, `README.md`: setup and exact reproduction instructions.
- `run_all.py`, `verify_results.py`: full experiment reproduction and numerical checks.
- `figures/`: three figures in vector PDF and PNG formats.
- `results/`: parameters, underlying figure/table data, policies, Q estimates,
  fresh episode results and verification summary.
- `MH6832_Report_Wu_Mengze.tex`, `MH6832_Report_Wu_Mengze.pdf`: filled report.
- `MH6832_Assignment.pdf`, `MH6832_Report_Template.tex`: unchanged supplied files.

Upload all required Python files, including **`market.py`**, to your own accessible
GitHub repository. Include results, figures and report sources to make inspection
easy; do not upload `.venv` or `__pycache__`. Paste the repository URL into
NTULearn and attach the compiled report PDF. The deadline is **7 December 2026,
00:00 Singapore time**, the midnight ending Sunday, 6 December.

## 7. References and assistance

- Supplied MH6832 assignment brief and report template.
- Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*,
  2nd ed., Chapters 4--5; the assigned Policy Iteration and Monte-Carlo Sampling lectures.
- Plotting workflow: Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M.
  (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research
  Agents*. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065).
- Development assistance: OpenAI Codex assisted with implementation, experiment
  execution, verification and report drafting. All reported experiment values
  were produced by the included code.
- Other students' code or work used: **None.**
