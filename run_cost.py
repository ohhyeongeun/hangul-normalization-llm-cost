"""Measure latency and energy. Writes out/cost.json. Token counts and accuracy come from the parent experiment (run_survey.py)."""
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

import cost
from config import MODELS


def main():
    os.makedirs("out", exist_ok=True)
    prog, R, raw = orx.progress(), {}, {}
    for label in MODELS:
        with prog.phase("measure " + label, total=cost.ROUNDS * len(cost.CONDITIONS), unit="blocks") as p:
            R[label], raw[label] = cost.measure(label, p)
            for c, v in R[label]["conditions"].items():
                p.row("cost", model=label, condition=c, tokens=round(v["token_ratio"][0], 2), time=round(v["read_time_ratio"][0], 2),
                      energy=round(v["read_energy_ratio"][0], 2))
        json.dump({"summary": R, "rounds": raw}, open("out/cost.json", "w"), indent=1)
    print("RESULTS_JSON_BEGIN\n" + json.dumps(R) + "\nRESULTS_JSON_END")


if __name__ == "__main__":
    main()
