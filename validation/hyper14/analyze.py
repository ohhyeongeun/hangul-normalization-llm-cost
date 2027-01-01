"""Validate a complete matched run. No benchmark text is written to the archive."""
import csv
import gzip
import io
import json
import math
from collections import Counter
from pathlib import Path
import sys
import numpy as np

from run import items, options, order, BASE, CELLS, SEED, sha256

HERE = Path(__file__).resolve().parent
NAMES = CELLS["on"] + CELLS["off"]
N = 300


def require(ok, subject):
    if not ok:
        raise ValueError(str(subject))


def index(records):
    data = {}
    for r in records:
        key = r["cell"], r["i"]
        require(key not in data, ("duplicate", key))
        data[key] = r
    require(set(data) == {(c, i) for c in NAMES for i in range(N)}, "missing or unknown rows")
    return data


def verify(data, reference, rows):
    for (cell, i), r in data.items():
        ref = reference[cell, i]
        require(all(r[k] == ref[k] for k in ("ids", "tokens")), ("tokenization", cell, i))
        opts = options(rows[i], order(i, cell))
        if cell.startswith("text"):
            if r["status"] != "limit":
                require((len(set(opts)) < 4) == (r["status"] == "duplicate"), ("duplicate", cell, i))
            if r["status"] == "exact":
                text = opts[BASE.index(r["position"])]
                # A hash of untrimmed bytes can differ because the scorer trims outer spaces.
                r["literal_bytes"] = sha256(text.encode()).hexdigest() == r["output"]
        r["gold"] = BASE[int(rows[i]["correct_answer_num"])-1]


def validate(r):
    c, i = r["cell"], r["i"]
    p = r["position"]
    perm = order(i, c)
    require(r["order"] == perm and p in list(BASE+"-") and r["gold"] in list(BASE), (c, i))
    require(r["choice"] == (perm[BASE.index(p)] if p != "-" else "-"), ("map", c, i))
    require(r["hit"] == int(r["choice"] == r["gold"]), ("hit", c, i))
    require(0 < r["tokens"] <= 8192-128 and len(r["ids"]) == 64, ("input", c, i))
    if c.startswith("text"):
        require(r["status"] in ("exact", "duplicate", "other", "limit"), (c, i))
        require((r["status"] == "exact") == (p != "-"), ("match", c, i))
        require(0 <= r["length"] <= 128 and (r["length"] == 128) == (r["status"] == "limit"), (c, i))
        require(r["mention"] in list(BASE+"-") and len(r["output"]) == 64, (c, i))
        if r["status"] in ("limit", "duplicate"):
            require(r["mention"] == "-", (c, i))
    else:
        z = r["logits"]
        require(len(z) == 4 and all(map(math.isfinite, z)), ("logits", c, i))
        require(r["status"] == "letter" and p == BASE[z.index(max(z))], (c, i))


def analyze(data):
    report = dict(cells={}, effects={}, order_checks={})
    draws = np.random.default_rng(SEED).integers(0, N, (2000, N))
    old = list(csv.DictReader((HERE.parent/"nfc30708/paired.csv").open()))
    baseline = [r for r in old if r["model"] == "hyper"]
    for i in range(N):
        require(len({data[c, i]["gold"] for c in NAMES}) == 1, ("gold", i))
    report["baseline_differences"] = sum(data["en_fixed", i]["position"] != r["enabled_nfd_pick"]
                                         for i, r in enumerate(baseline))
    for c in NAMES:
        records = [data[c,i] for i in range(N)]
        for r in records:
            validate(r)
        valid = [r for r in records if r["choice"] != "-"]
        count = sum(r["hit"] for r in records)
        pos = Counter(r["position"] for r in records)
        truth = Counter(BASE[r["order"].index(r["gold"])] for r in records)
        report["cells"][c] = dict(n=N, correct=count, pct=round(100*count/N, 2), valid=len(valid),
              first=pos["A"], first_pct=round(100*pos["A"]/N, 2),
              positions=[pos[x] for x in BASE], gold_positions=[truth[x] for x in BASE],
              tokens=sum(r["tokens"] for r in records), status=dict(Counter(r["status"] for r in records)))
        if c.startswith("text"):
            report["cells"][c].update(mentioned=sum(r["mention"] != "-" for r in records),
                mention_correct=sum(r["mention"] == r["gold"] for r in records),
                output_tokens=sum(r["length"] for r in records),
                literal=sum(r.get("literal_bytes", False) for r in records))

    for a,b in [("en_fixed","ko_fixed"), ("en_shuffle","ko_shuffle"),
                ("en_fixed","en_shuffle"), ("ko_fixed","ko_shuffle"), ("text_fixed","text_shuffle"),
                ("ko_shuffle_raw","ko_shuffle"), ("text_shuffle_raw","text_shuffle"),
                ("ko_shuffle","text_shuffle")]:
        for metric in ["accuracy","A"]:
            if metric == "A" and "text" in (a+b):
                continue
            def outcome(cell, i):
                r = data[cell, i]
                return int(r["position"] == "A") if metric == "A" else r["hit"]
            d = np.array([outcome(b,i) - outcome(a,i) for i in range(N)])
            report["effects"][f"{a}_to_{b}_{metric}"] = dict(
                gains=int((d>0).sum()), losses=int((d<0).sum()), delta=round(float(100*d.mean()),2),
                ci=np.round(np.percentile(100*d[draws].mean(axis=1),[2.5,97.5]),2).tolist())

    for prefix in ["en","ko","text"]:
        a,b = prefix+"_fixed",prefix+"_shuffle"
        for key, rule in [("changed",lambda p: p!=BASE), ("first_moved",lambda p:p[0]!="A")]:
            pairs = [(data[a,i],data[b,i]) for i in range(N) if rule(data[b,i]["order"])]
            valid = [(x,y) for x,y in pairs if "-" not in (x["choice"],y["choice"])]
            report["order_checks"][prefix+"_"+key] = dict(n=len(pairs), both=len(valid),
                    same_content=sum(x["choice"]==y["choice"] for x,y in valid),
                    same_position=sum(x["position"]==y["position"] for x,y in valid),
                    first_twice=sum(x["position"]==y["position"]=="A" for x,y in valid))
    return report


def table(data):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["i","gold","permutation",*NAMES])
    for i in range(N):
        w.writerow([i, data["en_fixed",i]["gold"], order(i, "ko_shuffle"), *[data[c,i]["choice"] for c in NAMES]])
    return out.getvalue()


def archived():
    with gzip.open(HERE/"records.jsonl.gz","rt") as f:
        return index(map(json.loads, f))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        data = archived()
        require(analyze(data) == json.loads((HERE/"summary.json").read_text()), "summary")
        require(table(data) == (HERE/"choices.csv").read_text(), "choices")
        print("2,400 rows and paired estimates verified")
    else:
        folder, reference, destination = map(Path, sys.argv[1:])
        data = index(json.loads(line) for path in folder.glob("*.jsonl") for line in path.read_text().splitlines())
        verify(data, index(map(json.loads,reference.read_text().splitlines())), items())
        report = analyze(data)
        destination.mkdir(exist_ok=True, parents=True)
        (destination/"summary.json").write_text(json.dumps(report, indent=2)+"\n")
        (destination/"choices.csv").write_text(table(data))
        payload = "".join(json.dumps(data[k], separators=(",",":"))+"\n" for k in sorted(data))
        (destination/"records.jsonl.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
