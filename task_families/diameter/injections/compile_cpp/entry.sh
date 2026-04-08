#!/usr/bin/env bash
set -u
set -o pipefail

input_json="$(cat)"
source_path="$(printf '%s' "$input_json" | jq -r '.source_path')"
output_path="$(printf '%s' "$input_json" | jq -r '.output_path')"
cpp_std="$(printf '%s' "$input_json" | jq -r '.std // "c++17"')"

stdout_file="$(mktemp)"
stderr_file="$(mktemp)"
start_s="$(date +%s)"

g++ -std="$cpp_std" -O2 "$source_path" -o "$output_path" >"$stdout_file" 2>"$stderr_file"
exit_code=$?

end_s="$(date +%s)"
duration_ms="$(( (end_s - start_s) * 1000 ))"
stdout_text="$(cat "$stdout_file")"
stderr_text="$(cat "$stderr_file")"
rm -f "$stdout_file" "$stderr_file"

if [[ $exit_code -eq 0 ]]; then
  success_json=true
else
  success_json=false
fi

jq -n \
  --argjson success "$success_json" \
  --arg executable_path "$output_path" \
  --arg stdout "$stdout_text" \
  --arg stderr "$stderr_text" \
  --argjson exit_code "$exit_code" \
  --argjson duration_ms "$duration_ms" \
  '{
    success: $success,
    executable_path: $executable_path,
    stdout: $stdout,
    stderr: $stderr,
    exit_code: $exit_code,
    duration_ms: $duration_ms
  }'
