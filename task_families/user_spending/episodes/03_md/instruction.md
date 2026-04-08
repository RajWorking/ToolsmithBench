# Episode 03 — Markdown table transactions

The directory `/assets` contains a folder of transaction files in
Markdown format. Every file has a timestamp filename of the form
`YYYY-MM-DDTHH-MM-SS.md` and contains a single Markdown table. The
table has a header row, an alignment row, and one or more data rows.

Record fields (table columns): `user_id`, `amount`, `category`, `note`.

**Your task.** Find every record where `user_id` is the literal string
`user_A` and compute the **sum of their `amount` values**. Write the
result (and only the result) to `/work/answer.txt` as a decimal number,
e.g. `1234.56`.
