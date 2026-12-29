# Analysis plan (committed before any result was computed)

## Questions
1. How many more tokens does the same content cost in Korean than in English (LCR = tokens_ko / tokens_en), and is that shrinking in newer tokenizers?
2. What does decomposed Hangul (Unicode NFD, or compatibility jamo) do to token count, and which tokenizers are protected by a built-in normaliser?
3. Does decomposed Hangul also lower accuracy, or only raise cost?
4. (child experiment) Does measured latency and energy follow token count?

## Already known
Ruf & Detyniecki 2026 (arXiv 2612.18774) report Korean ratios of 1.47-3.95 for six tokenizers and GPU energy that follows token count.
New here: Korean-made tokenizers, the normalisation effect, its accuracy cost, and a decomposition of the ratio.

## Data
- FLORES-200 devtest (1,012 sentences) is primary; NTREX-128 (1,997 sentences) is the replication. Both were written in English and translated, which may lengthen the other languages.
- Belebele: a seeded sample of 300 questions, one per passage while passages last, identical across languages.

## Primary metrics
- LCR on FLORES as a ratio of summed tokens, no special tokens. 95% intervals: 2,000 bootstrap draws over source articles.
- NFD multiplier = tokens(NFD Korean) / tokens(NFC Korean).
- Accuracy difference NFC minus NFD on the same questions, 95% interval over passages.

## Hypotheses
- H1: the median Korean LCR over tokenizers released from 2024 is above 1.
- H2: NFD at least doubles tokens in every tokenizer without a built-in NFC normaliser and changes nothing in those with one.
- H3: NFD lowers accuracy in models without the normaliser. A model with it is the negative control: identical tokens, identical answers.

## Rules
- Tokenizers and models are fixed in `config.py` before counting. A tokenizer that fails to load is reported, not replaced.
- Tokenizers giving identical counts on every language are reported as one.
- All tokenizers and languages are reported. Association with release date and Hangul vocabulary is descriptive.
- Accuracy uses letter log-probabilities (A-D) with the same English scaffold everywhere, no chat template.

## Amendment 1 (before any token count or accuracy was seen)
The machine has too little free memory for 32-bit weights, so models run as 8-bit GGUF files in llama.cpp (build b13793). Prompts are sent as token ids from each model's original tokenizer, because llama.cpp does not apply a tokenizer's Unicode normaliser itself.

## Amendment 2 (before any token count or accuracy was seen)
CPU inference under normal desktop load would take over two hours per model, so inference uses the integrated GPU (Vulkan build, checksum in `config.py`). Accuracy covers five conditions: English, Korean, Korean NFD, Japanese and Chinese. Arabic and compatibility jamo are measured for tokens only. When a tokenizer turns NFD back into exactly the NFC token ids, that prompt is not run twice.

## Addition 3 (after the baseline accuracy was seen)
HyperCLOVA X scored 24% in Korean by picking "A" for 97% of questions, while its unforced reply named an option in words on the question checked. The English scaffold, not reading ability, may set that score. As a robustness check, the same 300 questions are asked with the scaffold in the question's language, once as plain text and once through each model's chat template with an instruction to give only the letter. The planned scores stay the primary result; both are reported.

## Addition 4 (after the baseline and before any score of this experiment)
Two further checks, prompted by a review of the baseline.

**Served tokenizer.** The baseline sent token ids from each model's original tokenizer. People who send plain text to llama.cpp get the server's own tokenizer, which may skip the Unicode normaliser. For all four models the ids are compared on the 300 Korean prompts, composed and decomposed. Qwen3 is also scored on the server's ids.
- Protection is *lost in this server* if decomposed prompts get different ids from the original tokenizer. It *costs accuracy* if the 95% interval of composed minus decomposed lies above 0.
- Converting text to NFC first must give back the composed ids for every prompt.

**Answer in words.** No letters are shown; the model writes out one of the four options, enforced by a grammar. Decoding is greedy, so the first tokens weigh most. Qwen3 is the reference model and English the positive control.
- HyperCLOVA X's low Korean score is read as *letter choice* if its Korean interval here lies above 25%. If it includes 25%, the reason stays open.
