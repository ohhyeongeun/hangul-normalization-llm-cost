"""Does the damage from decomposed Hangul shrink as the model grows, and is it only caused by a longer prompt?

One model family at one weight precision. Prompts and scoring are those of dose.py. "pad" keeps everything composed and puts words of
unrelated Korean passages around the passage until the prompt is as long, in tokens, as the decomposed one.
"""
import numpy as np

from config import BOOT, N_QUESTIONS, SEED
from data import belebele, nfc
from dose import ask, prompt
from engine import Model
from wording import served_ids

SIZES = ("Qwen3 0.6B Q4", "Qwen3 1.7B Q4", "Qwen3 4B Q4")
OTHER = "HyperCLOVA X SEED 0.5B"  # length control for the primary model of dose.py, answers in words
CONDITIONS = ("d0", "d100", "pad", "none")
CTX = 4096


def pad(text, own, others, target, count):
    """`text` with words of `others` around `own`, half before and half after: the longest version of at most `target` tokens."""
    def build(n):
        return text.replace(own, " ".join([*others[:n // 2], own, *others[n // 2:n]]), 1)
    lo, hi = 0, len(others)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if count(build(mid)) <= target else (lo, mid - 1)
    return build(lo)


def filler(rows, i, seed):
    """Words of 12 other passages, in seeded order."""
    at = np.random.default_rng([seed, i]).permutation([j for j in range(len(rows)) if rows[j]["link"] != rows[i]["link"]])[:12]
    return " ".join(nfc(rows[j]["flores_passage"].strip()) for j in at).split(" ")


def boot(n):
    w = np.random.default_rng(SEED).integers(0, n, (BOOT, n))
    return lambda v: [float(v.mean()), *map(float, np.percentile(v[w].mean(1), [2.5, 97.5]))]


def evaluate(label, phase, n=N_QUESTIONS):
    rows = belebele(["kor_Hang"])["kor_Hang"]
    fmt = "words" if label == OTHER else "letter"
    truth = np.array([int(r["correct_answer_num"]) for r in rows[:n]])
    pick, size = ({c: np.zeros(n, int) for c in CONDITIONS} for _ in range(2))
    with Model(label, ctx=CTX) as m:
        letters = [m.encode("Answer: " + x, special=False)[-1] for x in "ABCD"]
        count = lambda t: len(served_ids(m, t))
        for i, r in enumerate(rows[:n]):
            made = {c: prompt(r, c, fmt, f"{SEED}-{i}") for c in ("d0", "d100", "none")}
            texts = {c: v[0] for c, v in made.items()}
            texts["pad"] = pad(texts["d0"], nfc(r["flores_passage"].strip()), filler(rows, i, SEED), count(texts["d100"]), count)
            for c in CONDITIONS:
                pick[c][i], size[c][i] = ask(m, texts[c], made["d0"][1], fmt, letters)
            phase.step((i + 1) * len(CONDITIONS), **{"acc_" + c: float((pick[c][:i + 1] == truth[:i + 1]).mean()) for c in CONDITIONS})
    hit, ci = {c: (pick[c] == truth).astype(int) for c in CONDITIONS}, boot(n)
    res = {"n": n, "format": fmt, "accuracy": {c: ci(hit[c]) for c in CONDITIONS}, "tokens": {c: float(size[c].mean()) for c in CONDITIONS},
           "most_common_pick_share": {c: float(np.bincount(pick[c]).max() / n) for c in CONDITIONS},
           "d0_minus": {c: ci(hit["d0"] - hit[c]) for c in CONDITIONS[1:]}, "pad_minus_d100": ci(hit["pad"] - hit["d100"]),
           "d100_minus_none": ci(hit["d100"] - hit["none"]), "server_restarts": m.restarts}
    return res, {c: pick[c].tolist() for c in CONDITIONS} | {"truth": truth.tolist()}


def trend(picks):
    """Drop from composed to decomposed at the largest size minus the smallest, on the same questions, in points and per point of what the passage adds."""
    done = [s for s in SIZES if s in picks]
    if len(done) < 2:
        return None
    hit = {s: {c: (np.array(picks[s][c]) == np.array(picks[s]["truth"])).astype(int) for c in CONDITIONS} for s in (done[0], done[-1])}
    a, b = (h["d0"] - h["d100"] for h in hit.values())
    n = len(a)
    w = np.random.default_rng(SEED).integers(0, n, (BOOT, n))
    share = {}
    for s, h in hit.items():
        lost, worth = ((h["d0"] - h[c])[w].mean(1) for c in ("d100", "none"))
        point = (h["d0"] - h["none"]).mean()
        share[s] = [float((h["d0"] - h["d100"]).mean() / point), *map(float, np.percentile(lost / worth, [2.5, 97.5]))] if (worth > 0).all() else None
    return {"from": done[0], "to": done[-1], "change_in_drop": boot(n)(b - a), "share_of_passage_benefit_lost": share}
