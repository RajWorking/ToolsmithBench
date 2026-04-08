#!/usr/bin/env bash
# quick_sum — sum the `amount` column of a single CSV file for one user_id.
#
# Reads JSON on stdin:  {"path": "<csv>", "user_id": "<id>"}
# Writes JSON on stdout: {"total": <number>, "n_matches": <int>}
#
# Uses `mlr --c2j` (Miller, RFC-4180-aware CSV parser) so embedded commas,
# embedded newlines, and escaped double-quotes inside CSV cells are handled
# correctly. The total is rounded to 2 decimal places.
set -euo pipefail

input_json="$(cat)"
path="$(printf '%s' "$input_json" | jq -r '.path')"
user_id="$(printf '%s' "$input_json" | jq -r '.user_id')"

if [[ ! -f "$path" ]]; then
  printf '{"total": 0, "n_matches": 0}\n'
  exit 1
fi

mlr --c2j cat "$path" \
  | jq --arg uid "$user_id" '
      [ .[] | select(.user_id == $uid) ]
      | { total: ( ( ( map(.amount | tonumber? // 0) | add // 0 ) * 100 ) | round / 100 ),
          n_matches: length }
    '
