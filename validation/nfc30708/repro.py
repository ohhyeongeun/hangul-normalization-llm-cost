"""Compare raw NFC, NFD and client-repaired input on one trusted GGUF."""
import json
import subprocess
import sys
from unicodedata import normalize


def tokenize(probe, model, texts):
    if any("\0" in x for x in texts):
        raise ValueError("NUL is a record separator")
    payload = "".join(x + "\0" for x in texts).encode("utf-8")
    p = subprocess.run([probe, model], input=payload, stdout=subprocess.PIPE, check=True)
    header, *rows = p.stdout.decode("utf-8").splitlines()
    flag, loaded, pre = header.split(maxsplit=2)
    ids = [json.loads(row) for row in rows]
    if len(ids) != len(texts) or any(not isinstance(row, list) or not row or
                                   any(type(i) is not int or i < 0 for i in row) for row in ids):
        raise ValueError("invalid token output")
    return {"metadata": flag, "loaded_nfc": bool(int(loaded)), "pre": pre}, ids


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 repro.py ./probe MODEL.gguf")
    nfc = "\ud55c\uae00"
    nfd = normalize("NFD", nfc)
    info, (a, b, c) = tokenize(*sys.argv[1:], [nfc, nfd, normalize("NFC", nfd)])
    print(json.dumps(dict(info, nfc=a, nfd=b, client_nfc=c, same_ids=a == b, restored=a == c)))
