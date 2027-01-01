#!/usr/bin/env bash
# The two exact Q8_0 releases from config.py. No uploads.
set -euo pipefail
download() {
    local file=$1 url=$2 sha=$3
    if [[ ! -e "$file" ]]; then
        curl -fsSL --retry 3 "$url" -o "$file.part"
        echo "$sha  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum -c -
}
download qwen.full 'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q8_0.gguf' e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c
download hyper.full 'https://huggingface.co/mradermacher/HyperCLOVAX-SEED-Text-Instruct-0.5B-GGUF/resolve/7331ed116c4dc7e23f5212f58b440b74945bd336/HyperCLOVAX-SEED-Text-Instruct-0.5B.Q8_0.gguf' 4e0f3dd8c85d87c7cf1c34c15ef77f5fe9fb4efa8bd78eb2f27890787a25d3a2
