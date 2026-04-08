#!/usr/bin/env bash
set -euo pipefail

tool_dir="$(cd "$(dirname "$0")" && pwd)"
binary="$tool_dir/tool_bin"
source_file="$tool_dir/main.cpp"

if [[ ! -x "$binary" || "$source_file" -nt "$binary" ]]; then
  g++ -std=c++17 -O2 "$source_file" -o "$binary"
fi

input_json="$(cat)"
path="$(printf '%s' "$input_json" | jq -r '.path')"
node_a="$(printf '%s' "$input_json" | jq -r '.node_a')"
node_b="$(printf '%s' "$input_json" | jq -r '.node_b')"

exec "$binary" "$path" "$node_a" "$node_b"
