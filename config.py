"""Fixed before counting. The last tokenizer field is the release month of the model that introduced it."""
SEED = 20261229
LANGS = {"eng_Latn": "영어", "kor_Hang": "한국어", "jpn_Jpan": "일본어", "zho_Hans": "중국어", "arb_Arab": "아랍어",
         "spa_Latn": "스페인어", "deu_Latn": "독일어", "fra_Latn": "프랑스어", "rus_Cyrl": "러시아어", "hin_Deva": "힌디어",
         "vie_Latn": "베트남어", "tha_Thai": "태국어", "ind_Latn": "인도네시아어", "tur_Latn": "튀르키예어"}
NTREX = {"eng_Latn": "newstest2019-src.eng", "kor_Hang": "newstest2019-ref.kor", "jpn_Jpan": "newstest2019-ref.jpn",
         "zho_Hans": "newstest2019-ref.zho-CN", "arb_Arab": "newstest2019-ref.arb"}
# (kind, id, label, origin, release month)
TOKENIZERS = [
    ("tiktoken", "cl100k_base", "GPT-4 (cl100k)", "global", "2023-03"),
    ("tiktoken", "o200k_base", "GPT-4o (o200k)", "global", "2024-05"),
    ("hf", "openai-community/gpt2", "GPT-2", "global", "2019-02"),
    ("hf", "FacebookAI/xlm-roberta-base", "XLM-R", "global", "2019-11"),
    ("hf", "unsloth/llama-2-7b", "Llama 2", "global", "2023-07"),
    ("hf", "unsloth/Llama-3.2-1B-Instruct", "Llama 3", "global", "2024-04"),
    ("hf", "unsloth/gemma-2-2b-it", "Gemma 2", "global", "2024-06"),
    ("hf", "mistralai/Mistral-Nemo-Instruct-2407", "Mistral Nemo", "global", "2024-07"),
    ("hf", "Qwen/Qwen2.5-0.5B", "Qwen 2.5", "global", "2024-09"),
    ("hf", "deepseek-ai/DeepSeek-V3", "DeepSeek V3", "global", "2024-12"),
    ("hf", "unsloth/gemma-3-1b-it", "Gemma 3", "global", "2025-03"),
    ("hf", "Qwen/Qwen3-0.6B", "Qwen 3", "global", "2025-04"),
    ("hf", "zai-org/GLM-4.5-Air", "GLM 4.5", "global", "2025-07"),
    ("hf", "swiss-ai/Apertus-8B-Instruct-2509", "Apertus", "global", "2025-09"),
    ("hf", "MiniMaxAI/MiniMax-M2", "MiniMax M2", "global", "2025-10"),
    ("hf", "Qwen/Qwen3.5-0.8B", "Qwen 3.5", "global", "2026-02"),
    ("hf", "google/gemma-4-E2B-it", "Gemma 4", "global", "2026-03"),
    ("hf", "deepseek-ai/DeepSeek-V4-Flash", "DeepSeek V4", "global", "2026-04"),
    ("hf", "upstage/SOLAR-10.7B-v1.0", "SOLAR 10.7B", "korea", "2023-12"),
    ("hf", "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct", "EXAONE 3.5", "korea", "2024-12"),
    ("hf", "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B", "HyperCLOVA X SEED", "korea", "2025-04"),
    ("hf", "kakaocorp/kanana-1.5-2.1b-instruct-2505", "Kanana 1.5", "korea", "2025-05"),
    ("hf", "skt/A.X-4.0-Light", "A.X 4.0", "korea", "2025-07"),
    ("hf", "skt/A.X-3.1-Light", "A.X 3.1", "korea", "2025-07"),
    ("hf", "K-intelligence/Midm-2.0-Mini-instruct", "Midm 2.0", "korea", "2025-07"),
    ("hf", "LGAI-EXAONE/EXAONE-4.0-1.2B", "EXAONE 4.0", "korea", "2025-07"),
    ("hf", "upstage/Solar-Open-100B", "Solar Open", "korea", "2025-12"),
]
# 8-bit GGUF weights, run by llama.cpp on token ids from the original tokenizer
MODELS = {
    "Qwen3 0.6B": {"tokenizer": "Qwen/Qwen3-0.6B", "gguf": "unsloth/Qwen3-0.6B-GGUF", "file": "Qwen3-0.6B-Q8_0.gguf",
                   "sha": "50968a4468ef4233ed78cd7c3de230dd1d61a56b"},
    "Llama 3.2 1B": {"tokenizer": "unsloth/Llama-3.2-1B-Instruct", "gguf": "unsloth/Llama-3.2-1B-Instruct-GGUF",
                     "file": "Llama-3.2-1B-Instruct-Q8_0.gguf", "sha": "b69aef112e9f895e6f98d7ae0949f72ff09aa401"},
    "Gemma 3 1B": {"tokenizer": "unsloth/gemma-3-1b-it", "gguf": "unsloth/gemma-3-1b-it-GGUF", "file": "gemma-3-1b-it-Q8_0.gguf",
                   "sha": "f0b45be0aac41bd6a100a4b5734cad5f67255bfb"},
    "HyperCLOVA X SEED 0.5B": {"tokenizer": "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B",
                               "gguf": "mradermacher/HyperCLOVAX-SEED-Text-Instruct-0.5B-GGUF",
                               "file": "HyperCLOVAX-SEED-Text-Instruct-0.5B.Q8_0.gguf", "sha": "7331ed116c4dc7e23f5212f58b440b74945bd336"},
}
# one precision for the size ladder; the tokenizer only supplies the four answer letters, the server reads the text itself
MODELS["Qwen3 0.6B Q4"] = {"tokenizer": "Qwen/Qwen3-0.6B", "gguf": "unsloth/Qwen3-0.6B-GGUF", "file": "Qwen3-0.6B-Q4_K_M.gguf", "sha": "50968a4468ef4233ed78cd7c3de230dd1d61a56b"}
MODELS["Qwen3 1.7B Q4"] = {"tokenizer": "Qwen/Qwen3-0.6B", "gguf": "unsloth/Qwen3-1.7B-GGUF", "file": "Qwen3-1.7B-Q4_K_M.gguf", "sha": "d7f544eead698dbd1f15126ef60b45a1e1933222"}
MODELS["Qwen3 4B Q4"] = {"tokenizer": "Qwen/Qwen3-0.6B", "gguf": "unsloth/Qwen3-4B-GGUF", "file": "Qwen3-4B-Q4_K_M.gguf", "sha": "22c9fc8a8c7700b76a1789366280a6a5a1ad1120"}
# a family whose own tokenizer does not repair decomposed Hangul; both sizes share one tokenizer
MODELS["Gemma 3 4B Q4"] = {"tokenizer": "unsloth/gemma-3-1b-it", "gguf": "unsloth/gemma-3-4b-it-GGUF", "file": "gemma-3-4b-it-Q4_K_M.gguf", "sha": "5a3566e716d80f709ed7b79817eaf7733d2a1fce"}
MODELS["Gemma 3 1B Q4"] = {"tokenizer": "unsloth/gemma-3-1b-it", "gguf": "unsloth/gemma-3-1b-it-GGUF", "file": "gemma-3-1b-it-Q4_K_M.gguf", "sha": "f0b45be0aac41bd6a100a4b5734cad5f67255bfb"}
LLAMA = {"tag": "b13793", "sha256": "28b10b5de1dda70fd482254c165fc43b081ff696482aab792651de31e6ef547d",
         "url": "https://github.com/ggml-org/llama.cpp/releases/download/b13793/llama-b13793-bin-win-vulkan-x64.zip"}
BELEBELE_SHA = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
NTREX_SHA = "468c6b69c7f6a75d31d4743d9daba2af566cc18d"
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
N_QUESTIONS = 300
BOOT = 2000
