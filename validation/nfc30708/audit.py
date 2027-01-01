"""Compare both GGUF tokenizers with the study's pinned tokenizer.json files."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

import tokenizers
from measure import MODELS, FORMS, belebele, prompt, fingerprint
from config import MODELS as STUDY

LABELS = {"qwen": "Qwen3 0.6B", "hyper": "HyperCLOVA X SEED 0.5B"}


def require(condition, what):
    if not condition:
        raise ValueError(what)


def audit(directory):
    rows = belebele(["eng_Latn", "kor_Hang"])["kor_Hang"]
    pins = json.loads(Path("pins.json").read_text())
    study = json.loads(Path("results/wording.json").read_text())["summary"]
    summary = {}
    for model, label in LABELS.items():
        name = STUDY[label]["tokenizer"]
        path = Path(model + ".tokenizer.json")
        if not path.exists():
            url = f"https://huggingface.co/{name}/resolve/{pins[name]}/tokenizer.json"
            with urllib.request.urlopen(url, timeout=120) as response:
                raw = response.read()
            json.loads(raw)
            path.write_bytes(raw)
        tokenizer = tokenizers.Tokenizer.from_file(str(path))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        ref = {}
        for i, row in enumerate(rows):
            for form, fn in FORMS.items():
                ids = tokenizer.encode(prompt(row, fn)).ids
                ref[i, form] = fingerprint(map(str, ids))
            require(ref[i, "nfc"] == ref[i, "nfd"], (model, i, "HF mismatch"))
        opts = [tokenizer.encode("Answer: " + x, add_special_tokens=False).ids[-1] for x in "ABCD"]
        report = dict(tokenizer=name, revision=pins[name], version=tokenizers.__version__,
                      tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      weights_sha256=MODELS[model], options=opts, conditions={})
        original = {}
        for rev in ("parent", "pr"):
            for mode in ("ids", "nfc"):
                file = Path(directory) / f"{model}-{rev}-{mode}-0.jsonl"
                records = [json.loads(line) for line in file.read_text().splitlines()]
                got = {(r["i"], r["form"]): r for r in records}
                require(len(records) == len(got) == 600 and got.keys() == ref.keys(), file)
                for k, r in got.items():
                    require((r["model"], r["rev"], r["mode"]) == (model, rev, mode), file)
                    require(r["key"] == "absent" and r["options"] == opts, file)
                    fixed = rev == "pr" and mode == "nfc"
                    if rev == "parent" and mode == "ids":
                        original[k] = r["ids"]
                    require(r["ids"] == (ref[k] if fixed else original[k]), (file, k))
                for form in FORMS:
                    subset = [k for k in got if k[1] == form]
                    matches = sum(got[k]["ids"] == ref[k] for k in subset)
                    tokens = sum(got[k]["n"] for k in subset)
                    expected = "nfc" if fixed else form
                    require(matches == (300 if expected == "nfc" else 0), (file, form))
                    require(tokens == study[label]["served_tokenizer"][expected]["served_tokens"], file)
                    report["conditions"][f"{rev}/{mode}/{form}"] = dict(hf_matches=matches, tokens=tokens)
        report.update(pre=records[0]["pre"], nfc_key="absent")
        summary[model] = report
    return summary


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]), indent=2))
