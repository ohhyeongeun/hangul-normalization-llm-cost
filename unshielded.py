"""Can a larger model that was never shielded from decomposed Hangul read it? Gemma 3 at two sizes, on passages no earlier run used.

Qwen3's original tokenizer recomposes Hangul, so Qwen3 may never have been trained on the decomposed form. Gemma 3's does not.
Prompts and scoring are those of swap.py: the right or a wrong passage, composed or decomposed, answered by letter.
"""
import json
import random

import numpy as np

from config import BELEBELE_SHA, BOOT, SEED
from data import belebele, get, nfd
from dose import ask, prompt
from engine import Model
from swap import CTX, partners
from wording import served_ids

MODELS = ("Gemma 3 4B Q4", "Gemma 3 1B Q4")  # the first is primary
CONDITIONS = ("right_nfc", "wrong_nfc", "right_nfd", "wrong_nfd")
N = 300
LIMIT = .05  # the largest remaining effect that still counts as extending the claim


def new_questions(n=N):
    """n Korean questions on passages outside the 300 already used: one per passage first, then a second one for some."""
    base = f"https://huggingface.co/datasets/facebook/belebele/resolve/{BELEBELE_SHA}/data/"
    used = {r["link"] for r in belebele(["kor_Hang"])["kor_Hang"]}
    items = [json.loads(x) for x in get(base + "kor_Hang.jsonl", "belebele/kor_Hang.jsonl").decode("utf8").split("\n") if x]
    by_link = {}
    for r in sorted(items, key=lambda r: (r["link"], r["question_number"])):
        if r["link"] not in used:
            by_link.setdefault(r["link"], []).append(r)
    rng, links = random.Random(SEED + 1), sorted(by_link)
    rng.shuffle(links)
    for k in links:
        rng.shuffle(by_link[k])
    first, more = [by_link[k][0] for k in links], [r for k in links for r in by_link[k][1:]]
    if len(first) + len(more) < n:
        raise ValueError("not enough unused questions")
    return (first + more)[:n]


def boot(links):
    """Mean and 95% interval over passages: all questions of a drawn passage come along."""
    group = np.unique(links, return_inverse=True)[1]
    k = group.max() + 1
    w = np.random.default_rng(SEED).multinomial(k, np.full(k, 1 / k), BOOT)[:, group]

    def ci(v):
        return [float(v.mean()), *map(float, np.percentile(w @ v / w.sum(1), [2.5, 97.5]))]
    return ci


def summarise(picks):
    truth, ci = np.array(picks["truth"]), boot(picks["link"])
    hit = {c: (np.array(picks[c]) == truth).astype(int) for c in CONDITIONS}
    worth = {f: hit["right_" + f] - hit["wrong_" + f] for f in ("nfc", "nfd")}
    return {"n": len(truth), "passages": len(set(picks["link"])), "accuracy": {c: ci(hit[c]) for c in CONDITIONS},
            "right_minus_wrong": {f: ci(v) for f, v in worth.items()}, "content_lost": ci(worth["nfc"] - worth["nfd"]),
            "answers_changed_by_passage": {f: int((np.array(picks["right_" + f]) != np.array(picks["wrong_" + f])).sum()) for f in worth},
            "most_common_pick_share": {c: float(np.bincount(picks[c]).max() / len(truth)) for c in CONDITIONS}}


def verdict(s):
    nfc_low, (_, low, high) = s["right_minus_wrong"]["nfc"][1], s["right_minus_wrong"]["nfd"]
    if nfc_low <= 0:
        return "says nothing: the model does not use the composed passage"
    if low > 0:
        return "some content is read"
    return "claim extends" if high < LIMIT else "inconclusive"


def evaluate(label, phase, n=N):
    rows = new_questions()
    pick, size = ({c: [] for c in CONDITIONS} for _ in range(2))
    truth, links = [int(r["correct_answer_num"]) for r in rows], [r["link"] for r in rows]
    so_far = lambda: {c: pick[c] for c in CONDITIONS} | {"truth": truth[:len(pick["wrong_nfd"])], "link": links[:len(pick["wrong_nfd"])]}
    with Model(label, ctx=CTX) as m:
        letters = [m.encode("Answer: " + x, special=False)[-1] for x in "ABCD"]
        near = partners([len(served_ids(m, nfd(r["flores_passage"].strip()))) for r in rows], links)
        for i in range(n):
            other = rows[i] | {"flores_passage": rows[near[i]]["flores_passage"]}
            for c in CONDITIONS:
                text, opts = prompt(rows[i] if c.startswith("right") else other, "d0" if c.endswith("nfc") else "d100", "letter", "")
                a, b = ask(m, text, opts, "letter", letters)
                pick[c].append(a), size[c].append(b)
            phase.step((i + 1) * len(CONDITIONS), **{"acc_" + c: float(np.mean(np.array(pick[c]) == truth[:i + 1])) for c in CONDITIONS})
            if (i + 1) % 25 == 0:  # answers survive an interruption
                json.dump(so_far(), open(f"out/partial {label}.json", "w"))
    picks = so_far()
    s = summarise(picks)
    return s | {"verdict": verdict(s), "tokens": {c: float(np.mean(size[c])) for c in CONDITIONS}, "server_restarts": m.restarts}, picks
