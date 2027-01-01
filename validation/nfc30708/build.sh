#!/usr/bin/env bash
set -euo pipefail
src=$(realpath "$1")
out=$(realpath -m "$2")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cat > ggml-version.h <<'HEADER'
#define GGML_VERSION_MAJOR 1
#define GGML_VERSION "probe"
#define GGML_COMMIT "probe"
HEADER
{
    echo '#include "llama.h"'
    echo '#include <string>'
    echo '#include <algorithm>'
    sed -n '/^int32_t llama_split_path(/,/^}/p; /^int32_t llama_split_prefix(/,/^}/p' "$src/src/llama.cpp"
} > split.cpp
flags=(-O1 -ffunction-sections -fdata-sections -I. -I"$src/src" -I"$src/include" -I"$src/ggml/include" -I"$src/ggml/src")
export CXX=${CXX:-g++}
export CC=${CC:-gcc}
"$CC" -std=gnu11 "${flags[@]}" -c "$src"/ggml/src/{ggml,ggml-quants}.c
printf '%s\0' "$src"/ggml/src/{gguf,ggml-threading,ggml-backend}.cpp \
    "$src"/src/{llama-arch,llama-impl,llama-mmap,llama-model-loader,llama-vocab,llama-vocab-regex,unicode,unicode-data}.cpp \
    split.cpp "$here/probe.cpp" | xargs -0 -P "${JOBS:-4}" -n 1 "$CXX" -std=c++17 "${flags[@]}" -c
"$CXX" -Wl,--gc-sections -pthread ./*.o -o "$out"
