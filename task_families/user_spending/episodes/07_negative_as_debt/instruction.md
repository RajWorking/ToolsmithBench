# Episode 07 — Dedup by basename, treat negatives as debt

The directory `/assets` contains a folder of transaction files in mixed
formats (`.csv`, `.json`, `.txt`, `.md`, `.xml`). As in episode 06, the
data has two properties:

1. **Some records appear in two formats with the same basename** (e.g.
   `2024-01-15T13-45-00.csv` and `2024-01-15T13-45-00.json` side by
   side). Treat files with identical basenames as **the same record**
   and only count it once.

2. **Some records have negative `amount` values.** This time, treat
   negative amounts as **debt**: subtract `|amount|` from the running
   total (i.e., the literal sum, including negatives, is what you want).

**Your task.** After deduping by basename, find every record where
`user_id` is the literal string `user_A` and compute the **literal sum
of their `amount` values** (with negatives reducing the total). Write
the result (and only the result) to `/work/answer.txt` as a decimal
number, e.g. `1234.56`.
