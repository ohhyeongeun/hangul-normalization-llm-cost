"""Measured latency and energy of the same content in five conditions.

Reading: whole passages processed as prompts. Writing: tokens generated at a fixed length, scaled by how many tokens the same
sentences need. Conditions are shuffled inside every round, so slow drift in background load reaches all of them alike.
"""
import time

import numpy as np

from config import BOOT, SEED
from data import belebele, nfc, nfd
from engine import Model
from meter import Meter

CONDITIONS = {"en": ("eng_Latn", nfc), "ko": ("kor_Hang", nfc), "ko_nfd": ("kor_Hang", nfd),
              "ja": ("jpn_Jpan", nfc), "zh": ("zho_Hans", nfc), "ar": ("arb_Arab", nfc)}
ROUNDS, PASSAGES, WRITE = 12, 4, 48


def ci_ratio(num, den):
    """Ratio of per-round means with a 95% interval over rounds."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    w = np.random.default_rng(SEED).integers(0, len(num), (BOOT, len(num)))
    return [float(num.mean() / den.mean()), *map(float, np.percentile(num[w].mean(1) / den[w].mean(1), [2.5, 97.5]))]


def measure(label, phase, rounds=ROUNDS):
    langs = list(dict.fromkeys(l for l, _ in CONDITIONS.values()))
    sets, rng, meter = belebele(langs), np.random.default_rng([SEED, len(label)]), Meter()
    rec = {c: {k: [] for k in ("tokens", "read_s", "read_j", "write_s_per_tok", "write_j_per_tok")} for c in CONDITIONS}
    idle, done = [], 0
    with Model(label) as m:
        text = {c: [m.encode(f(r["flores_passage"].strip())) for r in sets[l][:rounds * PASSAGES]] for c, (l, f) in CONDITIONS.items()}
        for warm in ("en", "ko"):
            m.complete(text[warm][0])
        for r in range(rounds):
            idle.append(meter.watts(3))
            for c in rng.permutation(list(CONDITIONS)):
                part = text[c][r * PASSAGES:(r + 1) * PASSAGES]
                j, t = meter.joules(), time.perf_counter()
                for ids in part:
                    m.complete(ids)
                read_s, read_j = time.perf_counter() - t, meter.joules() - j
                j, t = meter.joules(), time.perf_counter()
                out = m.complete(part[0], n_predict=WRITE, ignore_eos=True)
                both_s, both_j = time.perf_counter() - t, meter.joules() - j
                if out["tokens_predicted"] != WRITE:
                    raise ValueError(f"{label}: wrote {out['tokens_predicted']} tokens, not {WRITE}")
                share = len(part[0]) / sum(map(len, part))
                d = rec[c]
                d["tokens"].append(sum(map(len, part)))
                d["read_s"].append(read_s)
                d["read_j"].append(read_j)
                d["write_s_per_tok"].append((both_s - read_s * share) / WRITE)
                d["write_j_per_tok"].append((both_j - read_j * share) / WRITE)
                done += 1
                phase.step(done, ms_per_token=1000 * read_s / d["tokens"][-1])
    en, res = rec["en"], {}
    base = np.median(idle)
    for c, d in rec.items():
        g = {k: np.array(v) for k, v in d.items()}
        e = {k: np.array(v) for k, v in en.items()}
        write = lambda x, k: x[k] * x["tokens"]  # writing the same passages would take this many tokens
        net = lambda x: x["read_j"] - base * x["read_s"]
        res[c] = {"token_ratio": ci_ratio(g["tokens"], e["tokens"]), "read_time_ratio": ci_ratio(g["read_s"], e["read_s"]),
                  "read_energy_ratio": ci_ratio(g["read_j"], e["read_j"]), "read_net_energy_ratio": ci_ratio(net(g), net(e)),
                  "write_time_ratio": ci_ratio(write(g, "write_s_per_tok"), write(e, "write_s_per_tok")),
                  "write_energy_ratio": ci_ratio(write(g, "write_j_per_tok"), write(e, "write_j_per_tok")),
                  "read_ms_per_token": float(1000 * g["read_s"].sum() / g["tokens"].sum()), "read_j_per_token": float(g["read_j"].sum() / g["tokens"].sum()),
                  "write_ms_per_token": float(1000 * g["write_s_per_tok"].mean()), "write_j_per_token": float(g["write_j_per_tok"].mean())}
    return {"rounds": rounds, "passages": rounds * PASSAGES, "idle_watts": [float(base), float(min(idle)), float(max(idle))], "conditions": res}, rec
