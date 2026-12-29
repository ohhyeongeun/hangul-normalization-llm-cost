"""Belebele reading comprehension by letter log-probability, one question at a time."""
import numpy as np

from config import BOOT, SEED
from data import belebele, nfc, nfd
from engine import Model

CONDITIONS = {"en": ("eng_Latn", nfc), "ko": ("kor_Hang", nfc), "ko_nfd": ("kor_Hang", nfd),
              "ja": ("jpn_Jpan", nfc), "zh": ("zho_Hans", nfc)}


def prompt(r, form):
    f = lambda k: form(r[k].strip())
    opts = "\n".join(f"{x}. {f('mc_answer' + str(i))}" for i, x in enumerate("ABCD", 1))
    return f"Passage: {f('flores_passage')}\n\nQuestion: {f('question')}\n{opts}\nAnswer:"


def evaluate(label, phase, n=None):
    sets = belebele(list(dict.fromkeys(l for l, _ in CONDITIONS.values())))
    n = n or len(sets["eng_Latn"])
    hit, size, pick = ({c: np.zeros(n, int) for c in CONDITIONS} for _ in range(3))
    done = same = 0
    with Model(label) as m:
        letters = [m.encode("Answer: " + x, special=False)[-1] for x in "ABCD"]
        if len(set(letters)) != 4:
            raise ValueError(f"{label}: answer letters are not single distinct tokens")
        for i in range(n):
            for c, (lang, form) in CONDITIONS.items():
                r = sets[lang][i]
                ids = m.encode(prompt(r, form))
                if c == "ko_nfd" and ids == ko_ids:  # the tokenizer undid the decomposition: same input, same answer
                    same += 1
                    pick[c][i], hit[c][i], size[c][i] = pick["ko"][i], hit["ko"][i], size["ko"][i]
                    done += 1
                    continue
                if c == "ko":
                    ko_ids = ids
                # the same large bonus on the four letters makes greedy decoding return the best of them
                out = m.complete(ids, logit_bias=[[x, 100.0] for x in letters], return_tokens=True)
                if out["tokens_evaluated"] != len(ids) or out.get("truncated"):
                    raise ValueError(f"{label}: server read {out['tokens_evaluated']} of {len(ids)} tokens")
                pick[c][i] = letters.index(out["tokens"][0]) + 1
                hit[c][i], size[c][i] = pick[c][i] == int(r["correct_answer_num"]), len(ids)
                done += 1
            phase.step(done, **{f"acc_{c}": float(hit[c][:i + 1].mean()) for c in ("en", "ko", "ko_nfd")})
    # one question per passage, so questions are the independent unit
    w = np.random.default_rng(SEED).integers(0, n, (BOOT, n))
    ci = lambda v: [float(v.mean()), *map(float, np.percentile(v[w].mean(1), [2.5, 97.5]))]
    res = {"n": n, "accuracy": {c: ci(hit[c]) for c in CONDITIONS}, "tokens": {c: float(size[c].mean()) for c in CONDITIONS},
           "ko_minus_nfd": ci(hit["ko"] - hit["ko_nfd"]),
           "en_minus_ko": ci(hit["en"] - hit["ko"]),
           "same_pick_nfc_nfd": float((pick["ko"] == pick["ko_nfd"]).mean()),
           "same_length_nfc_nfd": bool((size["ko"] == size["ko_nfd"]).all()),
           "most_common_pick_share": {c: float(np.bincount(pick[c]).max() / n) for c in CONDITIONS},
           "nfd_prompts_identical_to_nfc": same, "server_restarts": m.restarts}
    return res, {c: hit[c].tolist() for c in CONDITIONS}
