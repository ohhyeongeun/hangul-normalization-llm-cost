"""Gemma 3 at 4B and 1B on unused questions, right or wrong passage. Writes out/unshielded.json."""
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

import unshielded


def main():
    os.makedirs("out", exist_ok=True)
    prog, R, picks = orx.progress(), {}, {}
    for label in unshielded.MODELS:
        with prog.phase("score " + label, total=unshielded.N * len(unshielded.CONDITIONS), unit="prompts") as p:
            R[label], picks[label] = unshielded.evaluate(label, p)
            for c, v in R[label]["accuracy"].items():
                p.row("accuracy", model=label, condition=c, accuracy=round(v[0], 3))
        json.dump({"summary": R, "picks": picks}, open("out/unshielded.json", "w"), indent=1)
    print("RESULTS_JSON_BEGIN\n" + json.dumps(R) + "\nRESULTS_JSON_END")


if __name__ == "__main__":
    main()
