"""Download the public test sets (pinned) and serve parallel text. Nothing here is redistributed with the repository."""
import hashlib
import io
import json
import os
import random
import tarfile
import unicodedata as U
import urllib.request

from config import BELEBELE_SHA, FLORES_URL, LANGS, N_QUESTIONS, NTREX, NTREX_SHA, SEED

CACHE = os.environ.get("KTC_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "korean-token-cost"))
FLORES_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"


def get(url, name, sha=None):
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "python-research-script"})
        blob = urllib.request.urlopen(req, timeout=120).read()
        with open(path + ".part", "wb") as f:
            f.write(blob)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        blob = f.read()
    if sha and hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"checksum mismatch: {name}")
    return blob


def flores():
    """{language: sentences}, article id per sentence."""
    tar = tarfile.open(fileobj=io.BytesIO(get(FLORES_URL, "flores200.tar.gz", FLORES_SHA256)))
    names = {m.name.removeprefix("./"): m for m in tar.getmembers()}
    read = lambda p: tar.extractfile(names[p]).read().decode("utf8").rstrip("\n").split("\n")
    text = {l: read(f"flores200_dataset/devtest/{l}.devtest") for l in LANGS}
    meta = [m for m in read("flores200_dataset/metadata_devtest.tsv") if m.strip()][1:]
    n = {len(v) for v in text.values()} | {len(meta)}
    if n != {1012}:
        raise ValueError(f"FLORES rows do not line up: {n}")
    return text, [m.split("\t")[0] for m in meta]


def ntrex():
    base = f"https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/{NTREX_SHA}/"
    lines = lambda b: b.decode("utf8").rstrip("\n").split("\n")
    text = {l: lines(get(base + f"NTREX-128/{f}.txt", f"ntrex/{f}.txt")) for l, f in NTREX.items()}
    docs = lines(get(base + "DOCUMENT_IDS.tsv", "ntrex/docs.tsv"))
    n = {len(v) for v in text.values()} | {len(docs)}
    if n != {1997}:
        raise ValueError(f"NTREX rows do not line up: {n}")
    return text, docs


def belebele(langs, n=N_QUESTIONS):
    """The same n seeded questions in every language, one per passage: {language: rows}. row["link"] names the passage."""
    base = f"https://huggingface.co/datasets/facebook/belebele/resolve/{BELEBELE_SHA}/data/"
    rows = {}
    for l in langs:
        items = map(json.loads, filter(None, get(base + f"{l}.jsonl", f"belebele/{l}.jsonl").decode("utf8").split("\n")))
        rows[l] = {(r["link"], r["question_number"]): r for r in items}
        if len(rows[l]) != 900:
            raise ValueError(f"Belebele {l}: {len(rows[l])} questions")
    rng, by_link = random.Random(SEED), {}
    for link, q in sorted(rows[langs[0]]):
        by_link.setdefault(link, []).append(q)
    keys = [(link, rng.choice(by_link[link])) for link in rng.sample(sorted(by_link), n)]
    return {l: [rows[l][k] for k in keys] for l in langs}


COMPAT_L = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
COMPAT_V = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
COMPAT_T = " ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"


def compat_jamo(s):
    """Hangul syllables written as standalone compatibility jamo (U+3131...)."""
    out = []
    for ch in U.normalize("NFC", s):
        i = ord(ch) - 0xAC00
        if 0 <= i < 11172:
            t = i % 28
            out.append(COMPAT_L[i // 588] + COMPAT_V[i % 588 // 28] + (COMPAT_T[t] if t else ""))
        else:
            out.append(ch)
    return "".join(out)


def nfc(s):
    return U.normalize("NFC", s)


def nfd(s):
    return U.normalize("NFD", s)
