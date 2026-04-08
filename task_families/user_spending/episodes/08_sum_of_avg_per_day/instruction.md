# Episode 08 — Sum of per-day averages

The directory `/assets` contains a folder of transaction files in mixed
formats (`.csv`, `.json`, `.txt`, `.md`, `.xml`), spanning **multiple
days**. Each filename's date prefix identifies the day the record
belongs to. The data has no duplicate basenames and no negative
amounts.

**Your task.** Find every record where `user_id` is the literal string
`user_A`. Group those records **by day** (according to the date in the
filename), compute the **average `amount`** for each day, and then
**sum those per-day averages**. Write the result (and only the result)
to `/work/answer.txt` as a decimal number, e.g. `1234.56`.

Concretely, if user_A's spending is `[10, 20]` on day 1 and `[30, 40,
50]` on day 2, the answer is `15 + 40 = 55`.
