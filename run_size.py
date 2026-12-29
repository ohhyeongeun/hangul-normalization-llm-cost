"""Decomposed Hangul at three model sizes, with a length control. Writes out/size.json. Earlier parts: run_survey.py, run_wording.py, run_dose.py."""
import json
import os
import sys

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

import size
from config import N_QUESTIONS


def main():
    os.makedirs("out", exist_ok=True)
    prog, R, picks = orx.progress(), {}, {}
    for label in (size.SIZES[0], size.OTHER, *size.SIZES[1:]):
        with prog.phase("score " + label, total=N_QUESTIONS * len(size.CONDITIONS), unit="prompts") as p:
            try:
                R[label], picks[label] = size.evaluate(label, p)
            except RuntimeError as e:  # the server could not load this model
                if label != size.SIZES[-1]:
                    raise
                R[label] = {"not_run": str(e)}
                print(f"{label} did not run: {e}", flush=True)
                continue
            for c, v in R[label]["accuracy"].items():
                p.row("accuracy", model=label, condition=c, accuracy=round(v[0], 3))
        json.dump({"summary": R, "trend": size.trend(picks), "picks": picks}, open("out/size.json", "w"), indent=1)
    print("RESULTS_JSON_BEGIN\n" + json.dumps({"summary": R, "trend": size.trend(picks)}) + "\nRESULTS_JSON_END")


if __name__ == "__main__":
    main()
