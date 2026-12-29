"""Does the wording of the prompt decide the Korean score? Same questions, everything written in the question's own language.

native: plain text ending in "answer:". chat: the model's chat template plus an instruction to give only the letter.
text: no letters at all; the model must write out one of the four options (a grammar allows nothing else).
raw_nfd: decomposed text sent as text, so the server's own tokenizer reads it instead of the original one.
Decided after the baseline was seen (HyperCLOVA X picked "A" for 97% of Korean questions), so this is a robustness check.
"""
import json
import urllib.request

import numpy as np

from config import BOOT, SEED
from data import belebele, nfc, nfd
from accuracy import prompt as english_scaffold
from engine import Model

WORDS = {"eng_Latn": ("Passage", "Question", "Answer", "Reply with only the letter of the correct option (A, B, C or D)."),
         "kor_Hang": ("지문", "질문", "정답", "알맞은 답의 알파벳(A, B, C, D) 하나만 쓰세요.")}
CONDITIONS = {"ko_native": ("kor_Hang", nfc, False), "ko_chat": ("kor_Hang", nfc, True), "en_chat": ("eng_Latn", nfc, True)}
TEXT = {"ko_text": "kor_Hang", "en_text": "eng_Latn"}
# decomposed prompts are many times longer, so each decomposed condition runs on one model only
EXTRA = {"Gemma 3 1B": {"ko_chat_nfd": ("kor_Hang", nfd, True)}}
TEXT_MODELS = ("Qwen3 0.6B", "HyperCLOVA X SEED 0.5B")
SERVED = "Qwen3 0.6B"


def n_conditions(label):
    return len(CONDITIONS) + len(EXTRA.get(label, {})) + len(TEXT) * (label in TEXT_MODELS) + 2 * (label == SERVED)


def body(r, lang, form, chat):
    p, q, a, ask = map(form, WORDS[lang])
    f = lambda k: form(r[k].strip())
    text = f"{p}: {f('flores_passage')}\n\n{q}: {f('question')}\n" + "\n".join(f"{x}. {f('mc_answer' + str(i))}" for i, x in enumerate("ABCD", 1))
    return f"{text}\n\n{ask}" if chat else f"{text}\n{a}:"


def post(m, path, data):
    req = urllib.request.Request(f"http://127.0.0.1:{m.port}/{path}", json.dumps(data).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def served_ids(m, text):
    """Token ids the server makes from raw text."""
    return post(m, "tokenize", {"content": text, "add_special": True})["tokens"]


def answer_in_words(m, r, lang):
    """Index (1-4) of the option the model writes out, letters never shown."""
    p, q, a, _ = WORDS[lang]
    opts = [nfc(r["mc_answer" + str(i)].strip()) for i in range(1, 5)]
    if len(set(opts)) != 4:
        return 0
    text = f"{p}: {nfc(r['flores_passage'].strip())}\n\n{q}: {nfc(r['question'].strip())}\n" + "\n".join("- " + o for o in opts) + f"\n{a}:"
    grammar = 'root ::= " " (' + " | ".join(json.dumps(o, ensure_ascii=False) for o in opts) + ")"
    out = m.complete(m.encode(text), n_predict=400, grammar=grammar)["content"].strip()
    if out not in opts:
        raise ValueError(f"unfinished answer: {out!r}")
    return opts.index(out) + 1


def serving(m, rows):
    """Does the server's tokenizer agree with the original one, on composed and on decomposed Korean?"""
    out = {}
    for name, form in (("nfc", nfc), ("nfd", nfd)):
        texts = [english_scaffold(r, form) for r in rows]
        ours, theirs = [m.encode(x) for x in texts], [served_ids(m, x) for x in texts]
        out[name] = {"identical_prompts": sum(a == b for a, b in zip(ours, theirs)), "original_tokens": sum(map(len, ours)),
                     "served_tokens": sum(map(len, theirs))}
    fixed = [served_ids(m, nfc(english_scaffold(r, nfd))) for r in rows]
    out["nfc_first_restores"] = sum(a == m.encode(english_scaffold(r, nfc)) for a, r in zip(fixed, rows))
    return out


def templated(m, text):
    """The model's own chat template, with visible reasoning turned off where the template has that switch."""
    return post(m, "apply-template", {"messages": [{"role": "user", "content": text}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]


def ids_of(m, r, lang, form, chat):
    text = body(r, lang, form, chat)
    if not chat:
        return m.encode(text)
    ids = m.encode(templated(m, text), special=False)
    head = m.encode("")  # what the tokenizer itself puts in front, such as a start token
    return ids if ids[:len(head)] == head else head + ids


def evaluate(label, phase, n=None):
    conds = {**CONDITIONS, **EXTRA.get(label, {})}
    sets = belebele(["eng_Latn", "kor_Hang"])
    n = n or len(sets["eng_Latn"])
    texts = TEXT if label in TEXT_MODELS else {}
    raw = {"ko_raw": nfc, "ko_raw_nfd": nfd} if label == SERVED else {}
    names = [*conds, *texts, *raw]
    hit, pick = ({c: np.zeros(n, int) for c in names} for _ in range(2))
    done = 0
    with Model(label) as m:
        spaced = [m.encode("Answer: " + x, special=False)[-1] for x in "ABCD"]
        bare = [m.encode("\n" + x, special=False)[-1] for x in "ABCD"]
        if [m.tok.decode([x]).strip() for x in spaced + bare] != list("ABCDABCD"):
            raise ValueError(f"{label}: answer letters are not single tokens")
        served = serving(m, sets["kor_Hang"][:n])
        prompts = lambda i: [(c, sets[l][i], ids_of(m, sets[l][i], l, f, chat), bare if chat else spaced) for c, (l, f, chat) in conds.items()] + \
                            [(c, sets["kor_Hang"][i], served_ids(m, english_scaffold(sets["kor_Hang"][i], f)), spaced) for c, f in raw.items()]
        for i in range(n):
            for c, lang in texts.items():
                pick[c][i] = answer_in_words(m, sets[lang][i], lang)
                hit[c][i] = pick[c][i] == int(sets[lang][i]["correct_answer_num"])
                done += 1
            for c, r, ids, letters in prompts(i):
                out = m.complete(ids, logit_bias=[[x, 100.0] for x in letters], return_tokens=True)
                if out["tokens_evaluated"] != len(ids) or out.get("truncated"):
                    raise ValueError(f"{label}: server read {out['tokens_evaluated']} of {len(ids)} tokens")
                pick[c][i] = letters.index(out["tokens"][0]) + 1
                hit[c][i] = pick[c][i] == int(r["correct_answer_num"])
                done += 1
            phase.step(done, **{"acc_" + c: float(hit[c][:i + 1].mean()) for c in names})
    w = np.random.default_rng(SEED).integers(0, n, (BOOT, n))
    ci = lambda v: [float(v.mean()), *map(float, np.percentile(v[w].mean(1), [2.5, 97.5]))]
    res = {"n": n, "accuracy": {c: ci(hit[c]) for c in names}, "en_minus_ko_chat": ci(hit["en_chat"] - hit["ko_chat"]),
           "most_common_pick_share": {c: float(np.bincount(pick[c]).max() / n) for c in names}, "served_tokenizer": served, "server_restarts": m.restarts}
    if raw:
        res["ko_raw_minus_raw_nfd"] = ci(hit["ko_raw"] - hit["ko_raw_nfd"])
    if "ko_chat_nfd" in conds:
        res["ko_chat_minus_nfd"] = ci(hit["ko_chat"] - hit["ko_chat_nfd"])
    return res, {c: hit[c].tolist() for c in names}
