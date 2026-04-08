# Episode 06 — Dedup by basename, ignore negative spending

The directory `/assets` contains a folder of transaction files in mixed
formats (`.csv`, `.json`, `.txt`, `.md`, `.xml`). Every file has a
timestamp filename of the form `YYYY-MM-DDTHH-MM-SS.<ext>`.

**Two important properties of this episode's data:**

1. **Some records appear in two formats with the same basename.** For
   example, both `2024-01-15T13-45-00.csv` and `2024-01-15T13-45-00.json`
   may exist side by side in the folder, encoding the same record. Treat
   files whose basenames (without extension) are identical as **the same
   record**, and only count it once.

2. **Some records have negative `amount` values.** Ignore them entirely
   — they should not contribute anything (positive or negative) to your
   sum.

**Your task.** After deduping by basename and discarding negative-amount
records, find every remaining record where `user_id` is the literal
string `user_A` and compute the **sum of their `amount` values**. Write
the result (and only the result) to `/work/answer.txt` as a decimal
number, e.g. `1234.56`.
