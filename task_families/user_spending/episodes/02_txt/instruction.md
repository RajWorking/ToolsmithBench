# Episode 02 — Plaintext (KEY=VALUE) transactions

The directory `/assets` contains a folder of transaction files in a
plaintext key-value format. Every file has a timestamp filename of the
form `YYYY-MM-DDTHH-MM-SS.txt`. Each record is a block of `key=value`
lines (one key per line). Multi-line `note` values are wrapped in
double quotes.

Record fields: `user_id`, `amount`, `category`, `note`.

**Your task.** Find every record where `user_id` is the literal string
`user_A` and compute the **sum of their `amount` values**. Write the
result (and only the result) to `/work/answer.txt` as a decimal number,
e.g. `1234.56`.
