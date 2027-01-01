#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# != 3 ]]; then
    echo 'Usage: bash rebuild.sh B13793_DIR PARENT_DIR PR_DIR' >&2
    exit 2
fi
dirs=("$1" "$2" "$3")
tags=(old b h)
out=$(mktemp -d ./hangul-check.XXXXXXXX)
echo "Output directory: $out" >&2
for i in 0 1 2; do
    (cd "${dirs[i]}" && sha256sum --quiet -c "$here/checksums/${tags[i]}.sha256")
    bash "$here/build.sh" "${dirs[i]}" "$out/${tags[i]}_probe"
done
model="$3/models/ggml-vocab-qwen2.gguf"
python3 "$here/repro.py" "$out/h_probe" "$model" > "$out/minimal.json" 2> "$out/minimal.log"
python3 "$here/regression.py" "$model" "$out/old_probe" "$out/b_probe" "$out/h_probe" > "$out/results.json" 2> "$out/run.log" || {
    tail -15 "$out/run.log" >&2
    exit 1
}
cat "$out/minimal.json"
grep ' / 11172$' "$out/run.log"
