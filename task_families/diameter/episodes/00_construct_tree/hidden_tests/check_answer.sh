#!/usr/bin/env bash
set -euo pipefail

work_dir="${WORK_DIR:-/work}"
answer_path="$work_dir/answer.json"
expected='{"n":40,"adjacency":{"1":[2,3,4],"2":[1,5,6,7],"3":[1,8,9],"4":[1,10,11,12],"5":[2,13,14],"6":[2,15],"7":[2,16,17],"8":[3,18,19],"9":[3,20],"10":[4,21,22],"11":[4,23],"12":[4,24,25],"13":[5,26],"14":[5,27,28],"15":[6,29],"16":[7,30],"17":[7],"18":[8,31,32],"19":[8],"20":[9,33],"21":[10,34],"22":[10],"23":[11,35],"24":[12],"25":[12,36],"26":[13],"27":[14,37],"28":[14],"29":[15],"30":[16,38],"31":[18],"32":[18],"33":[20,39],"34":[21],"35":[23],"36":[25,40],"37":[27],"38":[30],"39":[33],"40":[36]}}'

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
