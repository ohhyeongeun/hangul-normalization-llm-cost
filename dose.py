"""Does decomposed Hangul stop a model from using the passage, or only from choosing a letter? And how much of it does it take?

Only the passage is decomposed; question and options stay composed. Text goes to the server as text, through its own tokenizer.
"""
import json
import random

import numpy as np

from config import BOOT, SEED
from data import belebele, nfc, nfd
from engine import Model
from wording import WORDS, served_ids

DOSES = {"d0": 0, "d5": .05, "d25": .25, "d100": 1}
PASSAGES = (*DOSES, "none")  # none: the question without its passage, the floor for comprehension
FORMATS = ("letter", "words")
MODELS = ("HyperCLOVA X SEED 0.5B", "Gemma 3 1B")  # the first is primary
CONDITIONS = [f"{f}_{p}" for f in FORMATS for p in PASSAGES]


def decompose(text, share, seed):
    """Decompose a share of the words that contain Hangul, at least one. A larger share always includes the smaller one's words."""
    words = nfc(text).split(" ")
    at = [i for i, w in enumerate(words) if nfd(w) != w]
    random.Random(seed).shuffle(at)
    for i in at[:max(1, round(share * len(at))) if share else 0]:
        words[i] = nfd(words[i])
    return " ".join(words)


def prompt(r, passage, fmt, seed):
    p, q, a, _ = WORDS["kor_Hang"]
    opts = [nfc(r["mc_answer" + str(i)].strip()) for i in range(1, 5)]
    head = "" if passage == "none" else f"{p}: {decompose(r['flores_passage'].strip(), DOSES[passage], seed)}\n\n"
    marks = [x + ". " for x in "ABCD"] if fmt == "letter" else ["- "] * 4
    return f"{head}{q}: {nfc(r['question'].strip())}\n" + "\n".join(m + o for m, o in zip(marks, opts)) + f"\n{a}:", opts


def answer(m, r, passage, fmt, seed, letters):
    return ask(m, *prompt(r, passage, fmt, seed), fmt, letters)


def ask(m, text, opts, fmt, letters):
    """Option chosen (1-4; 0 if the options are not distinct) and the prompt's length in tokens."""
    ids = served_ids(m, text)
    if fmt == "letter":
        out = m.complete(ids, logit_bias=[[x, 100.0] for x in letters], return_tokens=True)
        pick = letters.index(out["tokens"][0]) + 1
    elif len(set(opts)) != 4:
        return 0, len(ids)
    else:
        grammar = 'root ::= " " (' + " | ".join(json.dumps(o, ensure_ascii=False) for o in opts) + ")"
        out = m.complete(ids, n_predict=400, grammar=grammar)
        if out["content"].strip() not in opts:
            raise ValueError(f"unfinished answer: {out['content']!r}")
        pick = opts.index(out["content"].strip()) + 1
    if out["tokens_evaluated"] != len(ids) or out.get("truncated"):
        raise ValueError(f"server read {out['tokens_evaluated']} of {len(ids)} tokens")
    return pick, len(ids)


def evaluate(label, phase, n=None):
    rows = belebele(["kor_Hang"])["kor_Hang"][:n]
    n = len(rows)
    pick, size = ({c: np.zeros(n, int) for c in CONDITIONS} for _ in range(2))
    truth = np.array([int(r["correct_answer_num"]) for r in rows])
    with Model(label) as m:
        letters = [m.encode("Answer: " + x, special=False)[-1] for x in "ABCD"]
        for i, r in enumerate(rows):
            for f in FORMATS:
                for p in PASSAGES:
                    pick[f"{f}_{p}"][i], size[f"{f}_{p}"][i] = answer(m, r, p, f, f"{SEED}-{i}", letters)
            phase.step((i + 1) * len(CONDITIONS), **{"acc_" + c: float((pick[c][:i + 1] == truth[:i + 1]).mean()) for c in CONDITIONS})
    hit = {c: (pick[c] == truth).astype(int) for c in CONDITIONS}
    w = np.random.default_rng(SEED).integers(0, n, (BOOT, n))
    ci = lambda v: [float(v.mean()), *map(float, np.percentile(v[w].mean(1), [2.5, 97.5]))]
    res = {"n": n, "accuracy": {c: ci(hit[c]) for c in CONDITIONS}, "tokens": {c: float(size[c].mean()) for c in CONDITIONS},
           "most_common_pick_share": {c: float(np.bincount(pick[c]).max() / n) for c in CONDITIONS},
           "drop_from_d0": {f"{f}_{p}": ci(hit[f + "_d0"] - hit[f"{f}_{p}"]) for f in FORMATS for p in PASSAGES[1:]},
           "d100_minus_none": {f: ci(hit[f + "_d100"] - hit[f + "_none"]) for f in FORMATS}, "server_restarts": m.restarts}
    return res, {c: pick[c].tolist() for c in CONDITIONS} | {"truth": truth.tolist()}
