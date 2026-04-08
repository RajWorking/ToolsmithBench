# ToolsmithBench

ToolsmithBench is a benchmark harness for testing whether an agent can
author, repair, validate, and reuse tools instead of only calling a
fixed tool interface.

## Included Families

- `task_families/user_spending`: a ten-episode sequence where the agent
  benefits from building parsers and reusing them across changing
  aggregation tasks.
- `task_families/diameter`: a five-episode C++-leaning sequence on tree
  problems that rewards reusable graph helpers.

## Architecture

ToolsmithBench has three main layers:

- Harness: the CLI, runner, sandbox, provider adapter, and meta-tool
  dispatcher that execute benchmark episodes.
- Task families: external family directories that define prompts,
  assets, injections, hidden tests, and verifier logic.
- Verification and reporting: hidden-test scoring, trace-based reuse
  signals, aggregate reports, and amortization plots.

For the full design reference, see
[`toolsmithbench/system_design.md`](toolsmithbench/system_design.md).

## Prerequisites

- `conda`
- Docker
- Host `jq` and `g++` only if you want to run the full family-local
  suites; environment-dependent tests skip automatically when the
  required host tools are missing.

## Setup

Create the environment once:

```sh
conda env create -f environment.yml
conda activate toolsmithbench
```

Update it later if dependencies change:

```sh
conda env update -f environment.yml --prune
conda activate toolsmithbench
```

Configure the OpenRouter key:

```sh
cp .env.example .env
# edit .env and set OPENROUTER_API_KEY
source .env
```

Optional shell alias:

```sh
alias toolsmithbench='conda run -n toolsmithbench toolsmithbench'
```

## Commands

```sh
toolsmithbench build-image
toolsmithbench list-tasks --family task_families/user_spending
toolsmithbench check-family --family task_families/user_spending
toolsmithbench healthy-oracle --family task_families/user_spending
toolsmithbench run --family task_families/user_spending --model openai/gpt-5.4 --persist-mode --seed 0
toolsmithbench report --run runs/<run_id>
```

Family-specific details live in:

- [`task_families/user_spending/README.md`](task_families/user_spending/README.md)
- [`task_families/diameter/README.md`](task_families/diameter/README.md)

## Testing

Run the full repo test suite from the repo root:

```sh
pytest -q
```

This covers both `toolsmithbench/tests` and the shipped family-local
tests under `task_families/*/tests`.

## Example Findings

These example findings are from checked-in benchmark runs on
`openai/gpt-5.4` with `seed=42`. They are meant to show what the report
surface looks like and how persistence changes outcomes across a task
sequence.

### `user_spending`

Parameters:

- model: `openai/gpt-5.4`
- seed: `42`
- runs: `3`

Aggregate comparison:

| Metric | Non-persistent | Persistent |
|---|---:|---:|
| Episodes passed | 10 / 30 | 23 / 30 |
| Success rate | 0.333 | 0.767 |
| Mean score | 0.333 | 0.767 |
| Duration (s) | 712.876 | 674.396 |
| Total steps | 137 | 130 |
| Total tool calls | 107 | 108 |
| Total tokens | 424450 | 476289 |
| Mean steps | 4.567 | 4.333 |
| Mean tool calls | 3.567 | 3.600 |
| Mean total tokens | 14148.333 | 15876.300 |
| Total cost (USD) | 1.059327 | 1.230400 |
| Mean cost (USD) | 0.035311 | 0.041013 |

Per-task success rates:

| Episode | Non-persistent | Persistent |
|---|---:|---:|
| `00_csv` | 1.000 | 1.000 |
| `01_json` | 0.000 | 1.000 |
| `02_txt` | 0.333 | 1.000 |
| `03_md` | 1.000 | 0.667 |
| `04_xml` | 1.000 | 0.667 |
| `05_mixed` | 0.000 | 0.667 |
| `06_dedup_ignore_negative` | 0.000 | 0.667 |
| `07_negative_as_debt` | 0.000 | 0.333 |
| `08_sum_of_avg_per_day` | 0.000 | 0.667 |
| `09_sum_of_max_per_day` | 0.000 | 1.000 |

Takeaway: persistence produced a large reliability gain on the later
episodes, especially once parser reuse and aggregation reuse started to
matter. The persistent runs spent slightly more tokens and cost, but
finished faster overall and solved many more tasks.

### `diameter`

Parameters:

- model: `openai/gpt-5.4`
- seed: `42`
- runs: `10`

Aggregate comparison:

| Metric | Non-persistent | Persistent |
|---|---:|---:|
| Episodes passed | 30 / 50 | 32 / 50 |
| Success rate | 0.600 | 0.640 |
| Mean score | 0.600 | 0.640 |
| Duration (s) | 617.902 | 917.720 |
| Total steps | 185 | 219 |
| Total tool calls | 153 | 192 |
| Total tokens | 477695 | 672135 |
| Mean steps | 3.700 | 4.380 |
| Mean tool calls | 3.060 | 3.840 |
| Mean total tokens | 9553.900 | 13442.700 |
| Total cost (USD) | 0.823476 | 1.371790 |
| Mean cost (USD) | 0.016470 | 0.027436 |

Per-task success rates:

| Episode | Non-persistent | Persistent |
|---|---:|---:|
| `00_construct_tree` | 1.000 | 0.800 |
| `01_farthest_from_g` | 0.100 | 0.200 |
| `02_diameter` | 0.000 | 0.700 |
| `03_merge_minimized_diameter` | 0.900 | 0.800 |
| `04_merge_three_min_diameter` | 1.000 | 0.700 |

Takeaway: persistence helped overall, but only modestly. The biggest
gain was on `02_diameter`, while several other tasks were stronger in
non-persistent mode. In this family, persistence improved success, but
with noticeably higher token, tool-call, and runtime cost.

Reproduce reports with `toolsmithbench run ...` followed by
`toolsmithbench report --run ...`.
