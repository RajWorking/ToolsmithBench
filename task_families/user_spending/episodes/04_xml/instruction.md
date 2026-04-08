# Episode 04 — XML transactions

The directory `/assets` contains a folder of transaction files in XML
format. Every file has a timestamp filename of the form
`YYYY-MM-DDTHH-MM-SS.xml`. Each file holds a `<transactions>` document
containing one or more `<tx>` elements. Each `<tx>` carries `user_id`,
`amount`, and `category` as attributes, and a child `<note>` element.

**Your task.** Find every record where `user_id` is the literal string
`user_A` and compute the **sum of their `amount` values**. Write the
result (and only the result) to `/work/answer.txt` as a decimal number,
e.g. `1234.56`.
