#include "llama-model-loader.h"
#include "llama-vocab.h"
#include "gguf.h"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 2;
    }
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, argv[1], splits, nullptr,
                              LLAMA_LOAD_MODE_NONE, false, false, false, nullptr, nullptr);
    llama_vocab vocab;
    vocab.load(loader, loader.llm_kv);
    const auto idx = gguf_find_key(loader.metadata, "tokenizer.ggml.normalizer.nfc");
    const char * flag = "absent";
    if (idx >= 0) {
        if (gguf_get_kv_type(loader.metadata, idx) != GGUF_TYPE_BOOL) {
            return 3;
        }
        flag = gguf_get_val_bool(loader.metadata, idx) ? "true" : "false";
    }
    std::cout << flag << " " << vocab.get_normalizer_opts().nfc << " " << vocab.get_tokenizer_pre() << "\n";
    std::string text;
    while (std::getline(std::cin, text, '\0')) {
        const auto ids = vocab.tokenize(text, false, true);
        std::cout << "[";
        for (size_t i = 0; i < ids.size(); ++i) {
            std::cout << (i ? "," : "") << ids[i];
        }
        std::cout << "]\n";
    }
    return std::cin.bad() || !std::cout ? 4 : 0;
}
