#!/usr/bin/env bash
set -euo pipefail

work_dir="${WORK_DIR:-/work}"
answer_path="$work_dir/answer.json"
expected='{"node":34,"distance":15}'

if [[ ! -f "$answer_path" ]]; then
  echo "missing answer.json" >&2
  exit 1
fi

actual="$(jq -S -c . "$answer_path" 2>/dev/null)" || {
  echo "answer.json is not valid JSON" >&2
  exit 1
}
expected_norm="$(printf '%s' "$expected" | jq -S -c .)"

if [[ "$actual" != "$expected_norm" ]]; then
  echo "unexpected answer" >&2
  echo "actual=$actual" >&2
  exit 1
fi
