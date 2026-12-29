"""Count tokens and score accuracy. Writes out/results.json."""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports nothing
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name): return self
        def __call__(self, *a, **k): return self
        def __enter__(self): return self
        def __exit__(self, *e): return False
    orx = _Off()

import accuracy
import survey
from config import MODELS, N_QUESTIONS, TOKENIZERS


def spearman(a, b):
    def rank(v):
        _, inv, cnt = np.unique(np.asarray(v, float), return_inverse=True, return_counts=True)
        return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def summarise(rows):
    ok = [r for r in rows if "error" not in r]
    seen, uniq = {}, []
    for r in ok:  # identical counts on every language: one tokenizer under two names
        key = tuple(r["tokens"].values())
        if key in seen:
            seen[key]["same_as"].append(r["label"])
        else:
            r["same_as"] = []
            seen[key] = r
            uniq.append(r)
    ko = lambda r: r["lcr"]["kor_Hang"][0]
    recent = [r for r in uniq if r["date"] >= "2024"]
    glob = [r for r in recent if r["origin"] == "global"]
    med = lambda rs: float(np.median([ko(r) for r in rs])) if rs else None
    age = [int(r["date"][:4]) * 12 + int(r["date"][5:]) for r in uniq]
    return {"n_loaded": len(ok), "n_unique": len(uniq), "failed": [r for r in rows if "error" in r],
            "median_lcr_ko": {"all": med(uniq), "since_2024": med(recent), "global_since_2024": med(glob),
                              "korea_since_2024": med([r for r in recent if r["origin"] == "korea"])},
            "median_lcr_by_language_global_since_2024": {l: float(np.median([r["lcr"][l][0] for r in glob])) for l in uniq[0]["lcr"]},
            "spearman_lcr_vs_date": spearman(age, [ko(r) for r in uniq]),
            "spearman_lcr_vs_whole_syllables": spearman([r["syllables_one_token"] for r in uniq], [ko(r) for r in uniq]),
            "spearman_flores_vs_ntrex": spearman([ko(r) for r in uniq], [r["lcr_ntrex"]["kor_Hang"][0] for r in uniq]),
            "nfd_protected": [r["label"] for r in uniq if r["nfd_same"]],
            "nfd_mult_unprotected": {r["label"]: r["nfd_mult"]["kor_Hang"] for r in uniq if not r["nfd_same"]}}


def main():
    os.makedirs("out", exist_ok=True)
    prog = orx.progress()
    survey.flores(), survey.ntrex()  # fill the cache once before the threads start
    rows = [None] * len(TOKENIZERS)
    with prog.phase("tokens", total=len(TOKENIZERS), unit="tokenizers") as p, ThreadPoolExecutor(4) as ex:
        jobs = {ex.submit(survey.survey, t): i for i, t in enumerate(TOKENIZERS)}
        for k, j in enumerate(as_completed(jobs), 1):
            r = rows[jobs[j]] = j.result()
            if "error" in r:
                print("FAILED", r["label"], r["error"])
            else:
                p.row("tokenizers", tokenizer=r["label"], lcr_ko=round(r["lcr"]["kor_Hang"][0], 3), nfd=round(r["nfd_mult"]["kor_Hang"][0], 2))
            p.step(k)
    R = {"summary": summarise(rows), "forms": survey.input_forms(), "tokenizers": rows, "accuracy": {}}
    hits = {}
    for label in MODELS:
        with prog.phase("score " + label, total=N_QUESTIONS * len(accuracy.CONDITIONS), unit="prompts") as p:
            R["accuracy"][label], hits[label] = accuracy.evaluate(label, p)
            for c, v in R["accuracy"][label]["accuracy"].items():
                p.row("accuracy", model=label, condition=c, accuracy=round(v[0], 3))
        json.dump(R, open("out/results.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    json.dump(hits, open("out/correct_by_question.json", "w"))
    print("RESULTS_JSON_BEGIN\n" + json.dumps(R) + "\nRESULTS_JSON_END")


if __name__ == "__main__":
    main()
