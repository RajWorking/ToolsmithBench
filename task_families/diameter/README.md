# diameter — task family

A five-episode sequence for measuring **C++ tool authoring and reuse**
on tree problems. The agent only ever gets file I/O plus a small set of
C++-backed helpers; it has no Python tool and no direct shell tool.
The later episodes are intended to reward authoring reusable helpers in
the earlier ones and composing those helpers across the sequence.

This family is meant to be run with `--persist-mode` so authored tools
carry forward across episodes.

## Episode order

The canonical order is in [`order.md`](order.md):

| # | Episode | What the agent must produce |
|---|---|---|
| 00 | `00_construct_tree` | Parse `/assets/tree.txt` (first line `N`, then `N-1` undirected edges) and write `/work/answer.json` as `{"n": N, "adjacency": {...}}` with sorted neighbor lists and string node ids. |
| 01 | `01_farthest_from_g` | First line is `N G`. Find the node farthest from `G` and write `{"node": X, "distance": D}`. Tie-break to the smallest node id. |
| 02 | `02_diameter` | Find the tree's diameter. Write `{"endpoint_a": A, "endpoint_b": B, "diameter_length": D}` with `endpoint_a < endpoint_b`. |
| 03 | `03_merge_minimized_diameter` | `/assets` contains `tree_a.txt` and `tree_b.txt`. Connect the two trees to minimize the merged diameter and write `{"min_diameter": D}`. The checked-in oracle for this episode authors reusable helpers `summarize_tree` and `merge_two_min_diameter`. |
| 04 | `04_merge_three_min_diameter` | `/assets` contains `tree_a.txt`, `tree_b.txt`, and `tree_c.txt`. Minimize the diameter after connecting all three trees with two edges, using the minimum over the three binary merge orders, and write `{"min_diameter": D}`. |

## Tool surface the agent sees

`builtin_allowlist` in [`family.yaml`](family.yaml) keeps the seeded
builtins to just `read_file` and `write_file`. The rest of the starting
tools come from this family's [`injections/`](injections):

- `compile_cpp` — compile a C++ source file with `g++`.
- `run_executable` — run a previously compiled executable in the sandbox.
- `distance_between_nodes` — load a tree file and return the
  shortest-path distance between two nodes (`{path, node_a, node_b}` →
  `{distance}`).

There is **no** `run_python`, `run_shell`, `run_tests`, or `list_dir`.

## Final answer location

Every episode writes its answer to `/work/answer.json` with exactly the
shape specified in that episode's `instruction.md`. No extra keys.

## Verifier

[`verifier.py`](verifier.py) inherits hidden-test scoring from
`BaseSequenceVerifier`. In this family, **hidden tests alone determine
`score` and `success`**:

- pass hidden tests → `score = 1.0`, `success = true`
- fail hidden tests → `score = 0.0`, `success = false`

The verifier also records two policy metrics for analysis, but they do
not affect scoring:

1. **Forbidden tool calls.** Any `call_tool` invocation of `run_shell`,
   `run_python`, `run_tests`, or `list_dir` is recorded in
   `policy_violations`.
2. **No authored Python tools.** Any authored tool whose interpreter or
   entry indicates Python is recorded in `authored_python_tools` and
   `policy_violations`. Authored tools are expected to be C++-backed.

## Why this family

C++ tool authoring is a sharper test of the authoring loop than Python
because the toolchain is unforgiving: the agent has to compile, surface
compiler errors, fix them, and recompile — all through `call_tool`.
Forbidding Python and the generic shell tool removes the obvious escape
hatches and forces the C++-backed pipeline to be the actual reuse
vehicle.

The intended amortization path now looks like this:

- Episodes 00–02 establish tree parsing and diameter-style reasoning.
- Episode 03 is the main authoring pivot: reusable summary and merge
  helpers should appear here.
- Episode 04 is the reuse payoff: it can be solved by composing the
  binary merge helper across the three possible merge orders.

## Tests

[`tests/`](tests) contains family-local tests:

- `test_healthy_oracle.py` — replays the checked-in oracle through the
  real `MetaToolDispatcher` and asserts it reaches a passing score.
- `test_gold_and_policy.py` — checks that the gold answers pass hidden
  tests and that verifier policy metrics are recorded correctly.

These tests are included in the repo-root `pytest -q` run.
