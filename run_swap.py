"""Right or wrong passage, composed or decomposed. Writes out/swap.json."""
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

import swap
from config import N_QUESTIONS


def main():
    os.makedirs("out", exist_ok=True)
    prog, R, picks = orx.progress(), {}, {}
    if os.path.exists("resume/swap.json"):  # models that finished before the computer restarted
        done = json.load(open("resume/swap.json"))
        R, picks = done["summary"], done["picks"]
    for label in swap.MODELS:
        if label in R:
            continue
        with prog.phase("score " + label, total=N_QUESTIONS * len(swap.CONDITIONS), unit="prompts") as p:
            try:
                R[label], picks[label] = swap.evaluate(label, p)
            except RuntimeError as e:  # the server could not load this model
                if label != "Qwen3 4B Q4":
                    raise
                R[label] = {"not_run": str(e)}
                print(f"{label} did not run: {e}", flush=True)
                continue
            for c, v in R[label]["accuracy"].items():
                p.row("accuracy", model=label, condition=c, accuracy=round(v[0], 3))
        json.dump({"summary": R, "picks": picks}, open("out/swap.json", "w"), indent=1)
    print("RESULTS_JSON_BEGIN\n" + json.dumps(R) + "\nRESULTS_JSON_END")


if __name__ == "__main__":
    main()
