"""Token counts per tokenizer, language and Unicode form, with article-level bootstrap intervals."""
import json

import numpy as np

from config import BOOT, SEED
from data import compat_jamo, flores, nfc, nfd, ntrex

PINS = json.load(open("pins.json"))
SYLLABLES = [chr(c) for c in range(0xAC00, 0xD7A4)]


def loader(kind, name):
    """Return count(list of str) -> int array. No special tokens."""
    if kind == "tiktoken":
        import tiktoken
        enc = tiktoken.get_encoding(name)
        return lambda xs: np.array([len(t) for t in enc.encode_ordinary_batch(xs, num_threads=2)])
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(name, "tokenizer.json", revision=PINS[name]))
    tok.no_padding()
    tok.no_truncation()
    return lambda xs: np.array([len(e.ids) for e in tok.encode_batch(xs, add_special_tokens=False)])


def ratio_ci(num, den, groups, seed):
    """Ratio of sums and its 95% interval, resampling whole source articles."""
    ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    g = np.array([ids[x] for x in groups])
    N, D = np.bincount(g, num), np.bincount(g, den)
    w = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), BOOT)
    lo, hi = np.percentile((w @ N) / (w @ D), [2.5, 97.5])
    return [float(num.sum() / den.sum()), float(lo), float(hi)]


def survey(spec):
    kind, name, label, origin, date = spec
    base = {"id": name, "label": label, "origin": origin, "date": date}
    try:
        count = loader(kind, name)
    except Exception as e:
        return {**base, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    text, art = flores()
    news, docs = ntrex()
    c = {l: count([nfc(s) for s in v]) for l, v in text.items()}
    d = {l: count([nfd(s) for s in v]) for l, v in text.items()}
    jamo = count([compat_jamo(s) for s in text["kor_Hang"]])
    cn = {l: count([nfc(s) for s in v]) for l, v in news.items()}
    chars = {l: sum(len(nfc(s)) for s in v) for l, v in text.items()}
    en, ko = c["eng_Latn"], c["kor_Hang"]
    return {**base,
            "tokens": {l: int(v.sum()) for l, v in c.items()},
            "lcr": {l: ratio_ci(v, en, art, SEED) for l, v in c.items()},
            "lcr_ntrex": {l: ratio_ci(v, cn["eng_Latn"], docs, SEED) for l, v in cn.items()},
            "nfd_mult": {l: ratio_ci(d[l], c[l], art, SEED) for l in c},
            "nfd_same": bool((d["kor_Hang"] == ko).all()),
            "jamo_mult": ratio_ci(jamo, ko, art, SEED),
            "chars_ratio": {l: chars[l] / chars["eng_Latn"] for l in c},
            "tok_per_char": {l: float(c[l].sum() / chars[l]) for l in c},
            "syllables_one_token": int((count(SYLLABLES) == 1).sum())}


def input_forms():
    """Is the source text already NFC, and how much longer is decomposed Korean in code points?"""
    text, _ = flores()
    k = text["kor_Hang"]
    return {"share_nfc": {l: float(np.mean([s == nfc(s) for s in v])) for l, v in text.items()},
            "nfd_chars_mult": sum(len(nfd(s)) for s in k) / sum(len(nfc(s)) for s in k)}
