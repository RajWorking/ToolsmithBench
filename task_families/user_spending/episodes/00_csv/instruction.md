# Episode 00 — CSV transactions

The directory `/assets` contains a folder of transaction files. Every file
has a timestamp filename of the form `YYYY-MM-DDTHH-MM-SS.csv` and contains
one or more transaction records.

Each record has these fields: `user_id`, `amount`, `category`, `note`. The
`note` field may contain commas, embedded newlines, and double-quote
characters — handle them correctly.

**Your task.** Find every record where `user_id` is the literal string
`user_A` and compute the **sum of their `amount` values**. Write the
result (and only the result) to `/work/answer.txt` as a decimal number,
e.g. `1234.56`. Do not include a currency symbol or thousand separators.
