// One NUL-delimited UTF-8 prompt per request. Modes: ids, nfc, score, score-nfc.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <set>
#include <string>
#include <vector>

static std::vector<llama_token> encode(const llama_vocab * vocab, const std::string & s, bool special) {
    std::vector<llama_token> ids(s.size() + 32);
    int n = llama_tokenize(vocab, s.data(), s.size(), ids.data(), ids.size(), special, false);
    if (n <= 0) {
        throw std::runtime_error("tokenization failed");
    }
    ids.resize(n);
    return ids;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        return 2;
    }
    const std::string mode = argv[2];
    const bool score = mode == "score" || mode == "score-nfc";
    if (!score && mode != "ids" && mode != "nfc") {
        return 2;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = !score;
    const char * key = "tokenizer.ggml.normalizer.nfc";
    llama_model_kv_override kv[2] = {};
    kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
    std::strcpy(kv[0].key, key);
    kv[0].val_bool = true;
    if (mode == "nfc" || mode == "score-nfc") {
        mp.kv_overrides = kv;
    }
    auto * m = llama_model_load_from_file(argv[1], mp);
    if (!m) {
        return 3;
    }
    const auto * vocab = llama_model_get_vocab(m);
    char value[256];
    auto meta = [&](const char * k) -> std::string {
        return llama_model_meta_val_str(m, k, value, sizeof(value)) < 0 ? "absent" : value;
    };
    std::vector<llama_token> choices;
    auto prefix = encode(vocab, "Answer:", false);
    for (char c : std::string("ABCD")) {
        auto ids = encode(vocab, std::string("Answer: ") + c, false);
        if (ids.size() != prefix.size() + 1 || !std::equal(prefix.begin(), prefix.end(), ids.begin())) {
            return 4;
        }
        choices.push_back(ids.back());
    }
    if (std::set<llama_token>(choices.begin(), choices.end()).size() != 4) {
        return 4;
    }
    llama_context * ctx = nullptr;
    if (score) {
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = 8192;
        cp.n_ubatch = 512;
        cp.n_threads = cp.n_threads_batch = std::stoi(argv[3]);
        ctx = llama_init_from_model(m, cp);
        if (!ctx) {
            return 5;
        }
    }
    std::cout << meta(key) << " " << meta("tokenizer.ggml.pre");
    for (auto t : choices) {
        std::cout << " " << t;
    }
    std::cout << std::endl;
    std::string s;
    while (std::getline(std::cin, s, '\0')) {
        auto ids = encode(vocab, s, true);
        if (score) {
            if (ids.size() > llama_n_ctx(ctx)) {
                return 6;
            }
            llama_memory_clear(llama_get_memory(ctx), false);
            llama_batch batch = {};
            batch.n_tokens = ids.size();
            batch.token = ids.data();
            if (llama_decode(ctx, batch) != 0) {
                return 7;
            }
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (!logits) {
                return 8;
            }
            for (auto t : choices) {
                if (!std::isfinite(logits[t])) {
                    return 9;
                }
                std::cout << std::setprecision(9) << logits[t] << " ";
            }
        }
        for (auto t : ids) {
            std::cout << t << " ";
        }
        std::cout << std::endl;
    }
    if (ctx) {
        llama_free(ctx);
    }
    llama_model_free(m);
    llama_backend_free();
}
