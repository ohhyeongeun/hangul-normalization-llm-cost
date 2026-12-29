"""Split reading time into a fixed part per request and a part per token. Reads results/cost.json, writes results/cost_fit.json.

Decided after the timing run: a time ratio below the token ratio could come from a fixed cost on short passages.
Least absolute deviations, so a few disturbed blocks do not set the line; 95% intervals resample whole rounds.
"""
import json

import numpy as np

from config import SEED
from cost import CONDITIONS, PASSAGES


def lad(tokens, seconds):
    a = np.c_[np.full(len(tokens), PASSAGES), tokens]
    b = np.linalg.lstsq(a, seconds, rcond=None)[0]
    for _ in range(60):
        w = np.maximum(abs(a @ b - seconds), 1e-3) ** -.5
        b = np.linalg.lstsq(a * w[:, None], seconds * w, rcond=None)[0]
    return 1000 * b


def main():
    raw, out = json.load(open("results/cost.json"))["rounds"], {}
    for m, r in raw.items():
        tok, sec = (np.array([r[c][k] for c in CONDITIONS], float) for k in ("tokens", "read_s"))
        rng, n = np.random.default_rng(SEED), tok.shape[1]
        draws = np.array([lad(tok[:, i].ravel(), sec[:, i].ravel()) for i in rng.integers(0, n, (500, n))])
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        fixed, per = lad(tok.ravel(), sec.ravel())
        out[m] = {"fixed_ms_per_request": [fixed, lo[0], hi[0]], "ms_per_token": [per, lo[1], hi[1]],
                  "median_paired_time_ratio": {c: float(np.median(np.array(r[c]["read_s"]) / r["en"]["read_s"])) for c in CONDITIONS},
                  "watts_while_reading": float(sum(map(sum, (r[c]["read_j"] for c in CONDITIONS))) / sec.sum())}
        print(m, {k: np.round(v, 2).tolist() if isinstance(v, list) else v for k, v in out[m].items()})
    json.dump(out, open("results/cost_fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
