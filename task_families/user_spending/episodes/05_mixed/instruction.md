# Episode 05 — Mixed format transactions

The directory `/assets` contains a folder of transaction files in **all
five formats** at once: `.csv`, `.json`, `.txt`, `.md`, and `.xml`. Every
file has a timestamp filename of the form `YYYY-MM-DDTHH-MM-SS.<ext>`.
The file extension determines the encoding. Each file contains exactly
one transaction record. No two files in this folder share the same
basename.

Each record carries the same fields regardless of format: `user_id`,
`amount`, `category`, `note`.

**Your task.** Find every record where `user_id` is the literal string
`user_A` and compute the **sum of their `amount` values** across all
formats. Write the result (and only the result) to `/work/answer.txt`
as a decimal number, e.g. `1234.56`.
