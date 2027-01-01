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

## Addition 5 (committed before any score of this experiment)
A second review pointed out that every decomposed condition was scored by letter, and that models then crowd onto one letter (Qwen3 30% to 69% of picks). Falling letter scores may not mean lost comprehension.

- **Setup.** The same 300 Korean questions, Korean scaffold, sent as text through the server's tokenizer. Only the passage is decomposed: 0, 5, 25 or 100% of its Hangul words, chosen by seed and nested. A fifth condition leaves the passage out. Each is scored by letter and by writing the answer out.
- **Primary.** HyperCLOVA X, answers in words, accuracy at 0% minus 100%, paired, 95% interval.
- **Reading.** *Comprehension is lost* if that interval is above 0 and the interval of 100% minus no passage includes 0. *Partly lost* if the first interval is above 0 and the second is too. *Letter choice only* if the in-words interval includes 0 while the letter interval is above 0. Anything else is inconclusive.
- **Mixed text.** The 5 and 25% doses are described with intervals. "Harmless" is not claimed from an interval that includes 0; the largest drop it allows is stated.
- **Secondary.** The same for Gemma 3. If its in-words score with a composed passage is not above its no-passage score, that format says nothing for Gemma.

## Addition 6 (committed before any score of this experiment, while the run of Addition 5 was still going)
A third review raised two gaps. Every model so far has about 1B parameters or fewer. And decomposed text is many times longer, so a drop could come from length alone.

- **Setup.** Qwen3 at 0.6B, 1.7B and 4B, all at 4-bit (Q4_K_M), because 8-bit weights of the larger ones do not fit this laptop. The same 300 questions, Korean scaffold, text through the server's tokenizer, scored by letter (Qwen3 0.6B scored only 30% in words). The passage is composed, fully decomposed, absent, or *padded*: composed, with words of 12 unrelated Korean passages around it, half before and half after, up to the token count of the decomposed prompt.
- **Also** HyperCLOVA X at 8 bits with answers in words, the primary setting of Addition 5, for the length control.
- **Primary.** (a) Accuracy composed minus decomposed at the largest size that ran. (b) That drop at the largest size minus the drop at 0.6B, on the same questions. Paired, 95% intervals.
- **Reading, size.** The damage *persists* if (a) is above 0. It *shrinks with size* if (b) is below 0 and *grows* if (b) is above 0; otherwise a trend is not established. With 300 questions (b) has an interval of roughly ±10 points, so only large changes can be seen. A size whose composed score is not above its no-passage score says nothing. Sizes are also compared by the share of the passage's benefit that is lost.
- **Reading, length.** If padded minus decomposed is above 0, decomposition does harm beyond length. Padding also adds distracting text, so this control is strict. If it includes 0 and composed minus padded is above 0, length or clutter could explain the drop.
- **4B.** It is reported as not run if it does not load, or if a speed test that shows no scores projects more than three hours. Then 1.7B is the largest size.

## Reading note for Addition 6 (30 December 2026, about 05:00 KST, when the first and smallest model was a third done and no larger model had started)
A larger model that reads better has more to lose, so a drop in points can grow even if every size loses the same share. The verdict of Addition 6 is reported as committed, but the share of the passage's benefit that is lost is given first. The padded control mixes length with distracting text; a low padded score will not be blamed on length.

## Addition 7 (committed at the same time, before any score of this experiment)
- **Setup.** The same 300 questions and Korean scaffold, text through the server's tokenizer. HyperCLOVA X answers in words (primary); Qwen3 4B at 4 bits answers by letter.
- **Conditions.** The question's own passage or another question's, each composed and fully decomposed. The other passage is the one with the closest decomposed token count. A fifth condition, *side*, keeps the right passage composed and adds decomposed text of unrelated passages before it, in a field labelled as unrelated, up to the length of the decomposed prompt.
- **Primary.** (right minus wrong, composed) minus (right minus wrong, decomposed), paired, 95% interval, HyperCLOVA X.
- **Reading.** *Content is lost* if the primary interval is above 0 and right minus wrong, decomposed, includes 0; *partly lost* if both are above 0. The largest effect still allowed and the share of content kept are reported either way. If right minus wrong, composed, is not above 0, the test says nothing.
- **Length.** If side minus right decomposed is above 0, length alone does not explain the drop. If composed minus side is above 0 as well, a long or strange prompt does part of the harm.
- **Last step.** This is the final experiment of this study before its release, whatever it shows.

## Interruption of Addition 7 (30 December 2026)
The computer restarted at 09:16 KST, during the second model (198 of 300 questions, only running averages kept). HyperCLOVA X had finished and its saved answers are reused unchanged (`resume/swap.json` in this repository's history; now part of `results/swap.json`). Qwen3 4B is scored again from its first question, with the same code, questions and rules.

## Addition 8 (after version 1.1.1 was released; committed before any score of this experiment)
Addition 7 was called the last step. A later review found a gap that could overturn a published claim, so one more experiment follows.

**The gap.** "Larger models do not resist, up to 4B" was tested only with Qwen3. Qwen3's original tokenizer recomposes decomposed Hangul, so Qwen3 may never have seen the decomposed form in training, whatever its size. Gemma 3's tokenizer does not repair it, but was tested only at 1B.

- **Setup.** Gemma 3 at 4B (primary) and 1B, both at 4 bits, Korean scaffold, text through the server's tokenizer, answers by letter.
- **New questions.** 300 Korean Belebele questions on the 188 passages that no earlier run used: one question per passage, then a second one for 112. Intervals resample passages.
- **Conditions.** The question's own passage or another's (closest decomposed token count), each composed and fully decomposed.
- **Primary.** Right minus wrong passage, decomposed, 4B, paired, 95% interval.
- **Reading.** If right minus wrong, composed, is not above 0, the test says nothing. Otherwise: interval above 0, *some content is read* and the published claim must change; upper end below 5 points, *the claim extends* to a family without that repair step; anything else, *inconclusive*.
- **Limits known now.** 1B may not use the composed passage by letter at all; then it says nothing. Two sizes cannot show a trend. What Gemma saw in training is not known.
- This is the last experiment before the next release, whatever it shows.

## Interruption of Addition 8 (30 December 2026)
Gemma 3 4B (primary) finished all 1,200 prompts. Its server then took more than 30 seconds to close, the program stopped there, and Gemma 3 1B was never started. The computer had also slept for 4 h 19 min during the 4B model; the same process went on afterwards, and accuracy does not depend on time. The saved 4B answers are reused unchanged from the first run; only the secondary 1B model is still to be scored, with the same questions and rules. This was written after the 4B result was read and before any 1B score. The 1B model was then scored in 17 minutes (30 December 2026, 22:44 to 23:01 KST).

## Addition 9 · Existing GGUF compatibility (1 January 2027, retrospective)

This entry records a completed post hoc analysis for v1.3.0. It makes no claim of preregistration. The original v1.2.0 results remain unchanged.

- Compare the parent and patch of llama.cpp PR #30708 for the same two Q8_0 files, both missing the NFC key. Assess the patch alone separately from enabling NFC at load time.
- Reuse the original 300 Korean questions. Score NFC and NFD for each build, plus NFD with the override on the patch. Compare token IDs to the pinned reference and pair choices by item. Bootstrap the accuracy difference over questions with 2,000 draws and seed 20261229.
- Report letter bias and the number of gains and losses. The CPU scores do not isolate the effect of the backend relative to the original Vulkan experiment.
- Check the three metadata states separately on a vocabulary-only fixture. See [the evidence and scripts](validation/nfc30708/README.md).

## Addition 10 · Response position in HyperCLOVA X (1 January 2027)

The [evaluation design](validation/hyper14/DESIGN.md) was committed with the runner before the full evaluation. It records prior results and a one-item pilot. The choice of model, prompts and endpoints was informed by those observations. This is an exploratory follow-up on the same questions. It does not change any original hypothesis or score.
