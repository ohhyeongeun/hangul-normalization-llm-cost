"""Recount the archived answers. No inference is performed."""
import hashlib
import json
from pathlib import Path
import sys

if len(sys.argv) != 2:
    sys.exit("usage: python3 check_study.py path/to/results/wording.json")
data = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(data).hexdigest() != "ac551b9063d6823310f8c70ca4fab101682df6bb0d3f8a4c2fa475156c55d820":
    sys.exit("expected the original v1.2.0 results/wording.json (LF, exact bytes)")
archive = json.loads(data)
out = {}
for label in ("Qwen3 0.6B", "HyperCLOVA X SEED 0.5B"):
    summary = archive["summary"][label]
    served = summary["served_tokenizer"]
    a, b = (served[x]["served_tokens"] for x in ("nfc", "nfd"))
    out[label] = dict(n=summary["n"], nfc_tokens=a, nfd_tokens=b, ratio=b/a,
                      restored=served["nfc_first_restores"])
    if label == "Qwen3 0.6B":
        for key in ("ko_raw", "ko_raw_nfd"):
            answers = archive["correct_by_question"][label][key]
            if len(answers) != summary["n"] or sum(answers)/len(answers) != summary["accuracy"][key][0]:
                sys.exit("mismatch: " + key)
            out[label][key + "_correct"] = sum(answers)
print(json.dumps(out, indent=2))
