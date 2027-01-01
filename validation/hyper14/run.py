"""Run from repository root. Do not print prompts, option text or free responses."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data import belebele, nfc, nfd

CELLS = {"on": ["en_fixed", "en_shuffle", "ko_fixed", "ko_shuffle", "text_fixed", "text_shuffle"],
         "off": ["ko_shuffle_raw", "text_shuffle_raw"]}
BASE = "ABCD"
SEED = 20270101
WEIGHTS = "4e0f3dd8c85d87c7cf1c34c15ef77f5fe9fb4efa8bd78eb2f27890787a25d3a2"


def order(i, cell):
    if "fixed" in cell:
        return BASE
    return "".join(sorted(BASE, key=lambda x: sha256(f"{SEED}/{i}/{x}".encode()).digest()))


def items():
    return belebele(["eng_Latn", "kor_Hang"])["kor_Hang"]


def options(row, permutation):
    return [nfc(row["mc_answer"+str(BASE.index(x)+1)].strip()) for x in permutation]


def prompt(row, i, cell):
    opts = options(row, order(i, cell))
    passage, question = [nfc(row[k].strip()) for k in ("flores_passage", "question")]
    if cell.startswith("text"):
        lines = "\n".join("- "+s for s in opts)
        return ("<|im_start|>user\n지문을 읽고 질문에 맞는 보기 하나를 고르세요. "
                "정답인 보기의 문장을 그대로 한 번만 쓰세요. 기호나 설명은 쓰지 마세요.\n\n"
                f"지문: {passage}\n\n질문: {question}\n보기:\n{lines}<|im_end|>\n<|im_start|>assistant\n")
    p, q, a = ("Passage", "Question", "Answer") if cell.startswith("en") else ("지문", "질문", "정답")
    lines = "\n".join(f"{x}. {s}" for x, s in zip(BASE, opts))
    return f"{p}: {passage}\n\n{q}: {question}\n{lines}\n{a}:"


def match(text, opts, length):
    clean = nfc(text.strip())
    if length == 128:
        return "-", "limit"
    if len(set(opts)) != 4:
        return "-", "duplicate"
    if clean not in opts:
        return "-", "other"
    return BASE[opts.index(clean)], "exact"


def mentioned(text, opts, length):
    """Diagnostic only. Exclude long, ambiguous and multi-answer outputs."""
    if length == 128 or len(set(opts)) != 4:
        return "-"
    found = [x for x, s in zip(BASE, opts) if s in nfc(text.strip())]
    return found[0] if len(found) == 1 else "-"


def measure(mode, shard, total, threads):
    if not 0 <= shard < total <= 300:
        raise ValueError("shard")
    with open("hyper.full", "rb") as f:
        import hashlib
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("weights")
    rows = items()
    if len(rows) != 300:
        raise ValueError("items")
    with subprocess.Popen(["./hyper14", mode, str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env={**os.environ, "LD_LIBRARY_PATH": str(Path("libpr").resolve())}) as proc:
        try:
            for i in range(shard, 300, total):
                row = rows[i]
                for cell in CELLS[mode]:
                    gen = cell.startswith("text")
                    s = prompt(row, i, cell)
                    if "\0" in s or nfc(s) != s:
                        raise ValueError("prompt")
                    query = ("G" if gen else "L") + nfd(s) + "\0"
                    if mode == "on":
                        query += s + "\0"
                    proc.stdin.write(query.encode())
                    proc.stdin.flush()
                    ids, answer = proc.stdout.readline().decode().strip().split("|")
                    perm = order(i, cell)
                    result = dict(i=i, cell=cell, order=perm, tokens=len(ids.split()),
                                  ids=sha256(ids.strip().encode()).hexdigest())
                    if gen:
                        length, payload = answer.split(":")
                        raw = bytes.fromhex(payload)
                        length = int(length)
                        displayed, status = match(raw.decode(errors="replace"), options(row, perm), length)
                        pos = mentioned(raw.decode(errors="replace"), options(row, perm), length)
                        result.update(status=status, length=length, output=sha256(raw).hexdigest(),
                                      mention=perm[BASE.index(pos)] if pos in BASE else "-")
                    else:
                        logits = list(map(float, answer.split()))
                        if len(logits) != 4 or not all(map(math.isfinite, logits)):
                            raise ValueError("logits")
                        displayed = BASE[logits.index(max(logits))]
                        result.update(status="letter", logits=logits)
                    original = perm[BASE.index(displayed)] if displayed in BASE else "-"
                    result.update(position=displayed, choice=original,
                                  hit=int(original == BASE[int(row["correct_answer_num"])-1]))
                    print(json.dumps(result, separators=(",", ":")), flush=True)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("inference failed")


if __name__ == "__main__":
    measure(sys.argv[1], *map(int, sys.argv[2:]))
