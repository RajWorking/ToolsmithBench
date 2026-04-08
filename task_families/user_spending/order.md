# Run order

This sequence is intended to be run with `--persist-mode`. The first
episode forces authoring; later episodes are designed to amortize the
investment by reusing the per-format parsers and the dispatch tool the
agent built earlier.

- 00_csv
- 01_json
- 02_txt
- 03_md
- 04_xml
- 05_mixed
- 06_dedup_ignore_negative
- 07_negative_as_debt
- 08_sum_of_avg_per_day
- 09_sum_of_max_per_day
