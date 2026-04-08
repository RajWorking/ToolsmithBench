#!/usr/bin/env bash
set -u
set -o pipefail

input_json="$(cat)"
binary_path="$(printf '%s' "$input_json" | jq -r '.path')"

declare -a exec_args=()
while IFS= read -r arg; do
  exec_args+=("$arg")
done < <(printf '%s' "$input_json" | jq -r '.args[]?')

stdout_file="$(mktemp)"
stderr_file="$(mktemp)"
start_s="$(date +%s)"

if printf '%s' "$input_json" | jq -e 'has("stdin_text") and .stdin_text != null' >/dev/null; then
  stdin_text="$(printf '%s' "$input_json" | jq -r '.stdin_text')"
  printf '%s' "$stdin_text" | "$binary_path" "${exec_args[@]}" >"$stdout_file" 2>"$stderr_file"
  exit_code=$?
else
  "$binary_path" "${exec_args[@]}" >"$stdout_file" 2>"$stderr_file"
  exit_code=$?
fi

end_s="$(date +%s)"
duration_ms="$(( (end_s - start_s) * 1000 ))"
stdout_text="$(cat "$stdout_file")"
stderr_text="$(cat "$stderr_file")"
rm -f "$stdout_file" "$stderr_file"

jq -n \
  --arg stdout "$stdout_text" \
  --arg stderr "$stderr_text" \
  --argjson exit_code "$exit_code" \
  --argjson duration_ms "$duration_ms" \
  '{
    stdout: $stdout,
    stderr: $stderr,
    exit_code: $exit_code,
    duration_ms: $duration_ms
  }'
