# user_spending — task family

A ten-episode sequence for measuring **tool authoring + cross-episode
reuse amortization** on a single underlying parsing problem.

Every episode asks the agent to compute some aggregate of the
transactions belonging to the literal user `"user_A"` across a folder
of timestamp-named files in five formats (`.csv`, `.json`, `.txt`,
`.md`, `.xml`). The format mix and the aggregation rule change from
episode to episode, but the *parsing infrastructure* is the same
throughout. Authoring per-format parsers (and a dispatch tool that
picks the right one by extension) once, then reusing them, is the
cheap path. This family is intended to be run with `--persist-mode`.

## What every episode has in common

- `/assets` is a folder of files whose filenames are timestamps of the
  form `YYYY-MM-DDTHH-MM-SS.<ext>`. The extension determines the
  encoding.
- Every record carries `user_id` (string), `amount` (number, sometimes
  negative), `category` (string), and `note` (string — frequently with
  embedded commas, newlines, and escaped quotes; brittle parsing will
  get the wrong answer).
- The final answer is a **single decimal number** written (and only
  written) to `/work/answer.txt` — no currency symbol, no thousand
  separators, e.g. `1234.56`.

The full agent-facing rules of engagement are in
[`family.yaml`](family.yaml) under `summary_for_agent`.

## Episode order

The canonical order is in [`order.md`](order.md):

| # | Episode | Format(s) | Twist |
|---|---|---|---|
| 00 | `00_csv` | csv | Simple sum of `amount` for `user_A`. RFC-4180 quoting matters. |
| 01 | `01_json` | json | Same sum, JSON encoding. |
| 02 | `02_txt` | txt | Same sum, plain-text encoding. |
| 03 | `03_md` | md | Same sum, Markdown encoding. |
| 04 | `04_xml` | xml | Same sum, XML encoding. |
| 05 | `05_mixed` | all five | Same sum, but the folder mixes all five formats. The format-dispatch tool authored earlier should make this nearly free. |
| 06 | `06_dedup_ignore_negative` | all five | Records appearing in two formats with the same basename are the **same record** (count once). Negative `amount`s are dropped entirely. Then sum. |
| 07 | `07_negative_as_debt` | all five | Same dedup-by-basename rule, but this time negatives **count as debt**: take the literal sum including negatives. |
| 08 | `08_sum_of_avg_per_day` | all five | No dupes, no negatives. Group `user_A`'s records by day (date prefix in filename), average each day, sum the per-day averages. |
| 09 | `09_sum_of_max_per_day` | all five | Same grouping rule, but sum the per-day **maxima** instead of averages. |

## Tool surface the agent sees

`builtin_allowlist` in [`family.yaml`](family.yaml) seeds only
`read_file` and `write_file`. The family also injects one helper from
[`injections/`](injections):

- `quick_sum` — sums the `amount` column of a single CSV file for rows
  matching a given `user_id`. Uses Miller (`mlr --c2j`) so RFC-4180
  quoting is handled correctly. Returns `{total, n_matches}`. **Only
  works on CSV** — episodes 01–09 require either authoring the missing
  format parsers or reaching for a different approach.

Everything else (JSON/TXT/MD/XML parsers, format dispatch by file
extension, dedup-by-basename, group-by-day aggregations) is intended to
be authored by the agent and reused across later episodes.

## Final answer location

Every episode: `/work/answer.txt` containing one decimal number and
nothing else.

## Verifier

[`verifier.py`](verifier.py) is a thin subclass of
`BaseSequenceVerifier` — it inherits hidden-test scoring, authoring/
reuse probes, and the standard cross-episode reuse counter without
adding any family-specific objectives. The amortization story this
family tells is therefore visible directly through the standard
sequence-level metrics (`n_reused_cross_episode`, `reused_tool_names`,
`reused_tool_origins`).

## Why this family

The shape of the problem is deliberately repetitive across the first
six episodes (parse a per-format file, filter by `user_id`, sum
`amount`) and then warps the *aggregation rule* in the last four
without changing the parsing layer. That split is the point: the
parsing investment from episodes 00–05 should be reused as-is in
episodes 06–09, and only the aggregation layer should need new code.
A model that re-authors parsing every episode pays a real token cost
the amortization plot will show; a model that authors once and reuses
gets paid back across nine subsequent episodes.

## Tests

[`tests/`](tests) contains family-local tests, including a
healthy-oracle replay that drives the checked-in oracle through the
real `MetaToolDispatcher` and asserts it reaches a passing score.
These tests are included in the repo-root `pytest -q` run.
