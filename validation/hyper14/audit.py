"""Independently tokenize each request with the reference tokenizer."""
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer
from run import CELLS, items, nfd, prompt, sha256, WEIGHTS


def audit(path):
    info = json.loads((Path(__file__).resolve().parents[1] / "nfc30708/tokenizer_audit.json").read_text())["hyper"]
    assert sha256(path.read_bytes()).hexdigest() == info["tokenizer_sha256"]
    assert info["weights_sha256"] == WEIGHTS
    rows = items()
    records = []
    for mode, cells in CELLS.items():
        tokenizer = Tokenizer.from_file(str(path))
        if mode == "off":
            tokenizer.normalizer = None
        for prefix in ("Answer:", "정답:"):
            base = tokenizer.encode(prefix, add_special_tokens=False).ids
            for x, t in zip("ABCD", [362, 426, 356, 423]):
                assert tokenizer.encode(prefix+" "+x, add_special_tokens=False).ids == base + [t]
        for i, row in enumerate(rows):
            for cell in cells:
                text = prompt(row, i, cell)
                def ids(s):
                    return tokenizer.encode(s, add_special_tokens=not cell.startswith("text")).ids
                got = ids(nfd(text))
                assert (got == ids(text)) == (mode == "on")
                records.append(dict(i=i, cell=cell, tokens=len(got),
                                    ids=sha256(" ".join(map(str, got)).encode()).hexdigest()))
    return records


if __name__ == "__main__":
    for record in audit(Path(sys.argv[1])):
        print(json.dumps(record))
