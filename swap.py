"""Does any content of the passage survive decomposition? Right passage against a wrong one of the same decomposed length, in both forms.

"side" keeps the right passage composed and puts decomposed text of other passages in its own field, labelled as unrelated, until the
prompt is as long as the fully decomposed one: length and jamo without a broken passage.
"""
import numpy as np

from config import N_QUESTIONS, SEED
from data import belebele, nfd
from dose import ask, prompt
from engine import Model
from size import boot, filler
from wording import WORDS, served_ids

MODELS = {"HyperCLOVA X SEED 0.5B": "words", "Qwen3 4B Q4": "letter"}  # the first is primary
CONDITIONS = ("right_nfc", "wrong_nfc", "right_nfd", "wrong_nfd", "side")
SIDE = "참고 글(질문과 관계없음)"
CTX = 4608


def partners(lengths, links):
    """For each question, the passage of another question with the closest length; ties go to the lower number."""
    lengths, out = np.asarray(lengths), []
    for i, x in enumerate(lengths):
        gap = np.abs(lengths - x).astype(float)
        gap[[k == links[i] for k in links]] = np.inf
        out.append(int(gap.argmin()))
    return out


def side(text, words, target, count):
    """The composed prompt after a labelled field of decomposed unrelated words, at most `target` tokens long."""
    build = lambda n: f"{SIDE}: {nfd(' '.join(words[:n]))}\n\n{text}" if n else text
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if count(build(mid)) <= target else (lo, mid - 1)
    return build(lo)


def prompts(rows, i, j, fmt, count):
    r, other = rows[i], rows[i] | {"flores_passage": rows[j]["flores_passage"]}
    made = {"right_nfc": prompt(r, "d0", fmt, ""), "wrong_nfc": prompt(other, "d0", fmt, ""),
            "right_nfd": prompt(r, "d100", fmt, ""), "wrong_nfd": prompt(other, "d100", fmt, "")}
    texts = {c: v[0] for c, v in made.items()}
    texts["side"] = side(texts["right_nfc"], filler(rows, i, SEED), count(texts["right_nfd"]), count)
    return texts, made["right_nfc"][1]


def summarise(picks):
    truth = np.array(picks["truth"])
    hit = {c: (np.array(picks[c]) == truth).astype(int) for c in CONDITIONS}
    n, ci = len(truth), boot(len(truth))
    worth = {f: hit["right_" + f] - hit["wrong_" + f] for f in ("nfc", "nfd")}
    w = np.random.default_rng(SEED).integers(0, n, (2000, n))
    a, b = (worth[f][w].mean(1) for f in ("nfc", "nfd"))
    kept = [float(worth["nfd"].mean() / worth["nfc"].mean()), *map(float, np.percentile(b / a, [2.5, 97.5]))] if (a > 0).all() else None
    return {"n": n, "accuracy": {c: ci(hit[c]) for c in CONDITIONS}, "right_minus_wrong": {f: ci(worth[f]) for f in worth},
            "content_lost": ci(worth["nfc"] - worth["nfd"]), "share_of_content_kept": kept,
            "right_nfc_minus_side": ci(hit["right_nfc"] - hit["side"]), "side_minus_right_nfd": ci(hit["side"] - hit["right_nfd"]),
            "most_common_pick_share": {c: float(np.bincount(picks[c]).max() / n) for c in CONDITIONS}}


def evaluate(label, phase, n=N_QUESTIONS):
    rows, fmt = belebele(["kor_Hang"])["kor_Hang"], MODELS[label]
    truth = np.array([int(r["correct_answer_num"]) for r in rows[:n]])
    pick, size = ({c: np.zeros(n, int) for c in CONDITIONS} for _ in range(2))
    with Model(label, ctx=CTX) as m:
        letters = [m.encode("Answer: " + x, special=False)[-1] for x in "ABCD"]
        count = lambda t: len(served_ids(m, t))
        near = partners([count(nfd(r["flores_passage"].strip())) for r in rows], [r["link"] for r in rows])
        for i in range(n):
            texts, opts = prompts(rows, i, near[i], fmt, count)
            for c in CONDITIONS:
                pick[c][i], size[c][i] = ask(m, texts[c], opts, fmt, letters)
            phase.step((i + 1) * len(CONDITIONS), **{"acc_" + c: float((pick[c][:i + 1] == truth[:i + 1]).mean()) for c in CONDITIONS})
    picks = {c: pick[c].tolist() for c in CONDITIONS} | {"truth": truth.tolist()}
    return summarise(picks) | {"format": fmt, "tokens": {c: float(size[c].mean()) for c in CONDITIONS}, "server_restarts": m.restarts}, picks
