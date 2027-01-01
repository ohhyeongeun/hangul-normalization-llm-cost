#!/usr/bin/env bash
set -eu
g++ -std=c++17 -O3 -I"$1/include" -I"$1/ggml/include" validation/hyper14/infer.cpp -Llibpr -Wl,-rpath-link,libpr -lllama -o hyper14
