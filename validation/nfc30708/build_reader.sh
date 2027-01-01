#!/usr/bin/env bash
# Run from the project root. Build both pinned revisions in a fresh directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for pair in parent:6a72ead8115d17ffe8d37bd32d49cd1135548f96 pr:1daa229079e1959310c27f60f71bcc52cddd8a62; do
    tag=${pair%:*}
    sha=${pair#*:}
    src="$tmp/$tag"
    mkdir "$src"
    curl -fsSL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$sha" -o "$src.tgz"
    tar -xzf "$src.tgz" -C "$src" --strip-components=1
    sums=b
    if [[ "$tag" == pr ]]; then sums=h; fi
    (cd "$src" && sha256sum --quiet -c "$here/checksums/$sums.sha256")
    cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
        -DGGML_NATIVE="${NATIVE:-ON}" -DGGML_CCACHE=OFF -DBUILD_SHARED_LIBS=ON
    cmake --build "$src/build" --target llama -j "${JOBS:-4}"
    mkdir "lib$tag"
    cp -L "$src/build/bin/"*.so.* "lib$tag/"
    cp -L "$src/build/bin/"*.so "lib$tag/"
    g++ -O2 -std=c++17 -I"$src/include" -I"$src/ggml/include" "$here/reader.cpp" \
        -L"lib$tag" -Wl,--disable-new-dtags,-rpath,'$ORIGIN/lib'"$tag" -lllama -o "reader-$tag"
done
