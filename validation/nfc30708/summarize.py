"""Check every record against the 300 study items and the local token audit."""
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np

from measure import MODELS, belebele
from config import BOOT, SEED

CELLS = {"before_nfc": ("parent", "score", "nfc"),
         "before_nfd": ("parent", "score", "nfd"),
         "after_nfc": ("pr", "score", "nfc"),
         "after_nfd": ("pr", "score", "nfd"),
         "enabled_nfd": ("pr", "score-nfc", "nfd")}


def require(ok, subject):
    if not ok:
        raise ValueError(subject)


def records(folder):
    data = {}
    for path in Path(folder).glob("*.jsonl"):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = r["model"], r["rev"], r["mode"], r["form"], r["i"]
            require(key not in data, ("duplicate", key))
            data[key] = r
    return data


def analyze(items):
    by_cell = {c: np.array([int(row[c + "_hit"]) for row in items]) for c in CELLS}
    summary = {}
    for c, values in by_cell.items():
        summary[c] = dict(correct=int(values.sum()), n=len(values),
                          accuracy_pct=round(float(100 * values.mean()), 2),
                          tokens=sum(int(row[c + "_tokens"]) for row in items))
    w = np.random.default_rng(SEED).integers(0, len(items), (BOOT, len(items)))
    for a, b in [("before_nfd", "after_nfd"), ("before_nfd", "enabled_nfd"),
                 ("after_nfc", "enabled_nfd"), ("before_nfc", "after_nfc")]:
        delta = by_cell[b] - by_cell[a]
        summary[a + "_to_" + b] = dict(
            changes=sum(row[a + "_pick"] != row[b + "_pick"] for row in items),
            gains=int(sum(delta > 0)), losses=int(sum(delta < 0)),
            delta_pp=round(float(100 * delta.mean()), 2),
            ci95_pp=np.round(np.percentile(100 * delta[w].mean(1), [2.5, 97.5]), 2).tolist())
    return summary


def summarize(audit, scores, output):
    gold = belebele(["eng_Latn", "kor_Hang"])["kor_Hang"]
    require(len(gold) == 300 and len(scores) == 3000 and len(audit) == 4800, "incomplete run")
    report = {}
    all_rows = []
    for model in MODELS:
        items = []
        for i, question in enumerate(gold):
            row = dict(model=model, i=i)
            for label, (rev, mode, form) in CELLS.items():
                key = model, rev, mode, form, i
                x = scores[key]
                y = audit[model, rev, "ids" if mode == "score" else "nfc", form, i]
                require(all(x[t] == y[t] for t in ("pre", "key", "n", "ids", "options")), key)
                values = x["logits"]
                require(len(values) == 4 and all(map(math.isfinite, values)), key)
                pick = values.index(max(values)) + 1
                require(pick == x["pick"] and x["hit"] == int(pick == int(question["correct_answer_num"])), key)
                row[label + "_pick"] = "ABCD"[pick - 1]
                row[label + "_hit"] = x["hit"]
                row[label + "_tokens"] = x["n"]
            items.append(row)
        all_rows.extend(items)
        report[model] = analyze(items)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    (output / "accuracy.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(summarize(records(sys.argv[1]), records(sys.argv[2]), Path(sys.argv[3])), indent=2))
