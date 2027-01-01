"""Run from repository root. Store only answer scores and token fingerprints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from accuracy import prompt
from data import belebele, nfc, nfd

MODELS = {"qwen": "e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c",
          "hyper": "4e0f3dd8c85d87c7cf1c34c15ef77f5fe9fb4efa8bd78eb2f27890787a25d3a2"}
FORMS = {"nfc": nfc, "nfd": nfd}


def fingerprint(ids):
    return hashlib.sha256(" ".join(ids).encode()).hexdigest()


def worker(job):
    model, rev, shard, count, mode, folder, rows = job
    code = f"{model}-{rev}-{mode}-{shard}"
    path = folder / (code + ".jsonl")
    begin = time.monotonic()
    with path.open("x") as out, (folder / (code + ".log")).open("w") as err:
        with subprocess.Popen(["./reader-" + rev, model + ".full", mode, "1"],
                              env={**os.environ, "LD_LIBRARY_PATH": str(Path("lib" + rev).resolve())},
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as p:
            try:
                header = p.stdout.readline().decode().split()
                if len(header) != 6:
                    raise RuntimeError(code + " cannot load reader, see " + err.name)
                key, pre, *options = header
                if key != "absent" or len(options) != 4:
                    raise RuntimeError(code + " unexpected model")
                for i in range(shard, len(rows), count):
                    for form, fn in FORMS.items():
                        if mode == "score-nfc" and form == "nfc":
                            continue
                        text = prompt(rows[i], fn)
                        if "\0" in text:
                            raise ValueError("unexpected NUL")
                        p.stdin.write(text.encode() + b"\0")
                        p.stdin.flush()
                        line = p.stdout.readline().decode().split()
                        result = dict(i=i, form=form, model=model, rev=rev, mode=mode,
                                      pre=pre, key=key, options=list(map(int, options)))
                        if mode.startswith("score"):
                            scores = list(map(float, line[:4]))
                            line = line[4:]
                            pick = scores.index(max(scores)) + 1
                            result.update(logits=scores, pick=pick,
                                          hit=int(pick == int(rows[i]["correct_answer_num"])))
                        if not 0 < len(line) <= 8192:
                            raise RuntimeError(code + " invalid length")
                        result.update(n=len(line), ids=fingerprint(line))
                        print(json.dumps(result, separators=(",", ":")), file=out, flush=True)
                    if (i - shard) % (count * 10) == 0:
                        print(code, i, round(time.monotonic() - begin, 2), flush=True)
            finally:
                p.stdin.close()
            if p.wait() != 0:
                raise RuntimeError(code + " failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--part", type=int, help="run a single zero-based shard per model and revision")
    parser.add_argument("--activated", action="store_true", help="score PR NFD with explicit NFC override only")
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    for model, sha in MODELS.items():
        with open(model + ".full", "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(model + " weights")
    rows = belebele(["eng_Latn", "kor_Hang"])["kor_Hang"][:args.limit]
    count = 1 if args.audit else args.shards
    shards = range(count) if args.part is None else [args.part]
    if count < 1 or not all(0 <= s < count for s in shards) or not 1 <= args.limit <= 300:
        parser.error("invalid shard or limit")
    if args.audit and args.activated:
        parser.error("choose audit or activated")
    revisions = ("pr",) if args.activated else ("parent", "pr")
    modes = ("ids", "nfc") if args.audit else ("score-nfc",) if args.activated else ("score",)
    jobs = [(m, r, s, count, mode, args.out, rows)
            for s in shards for m in MODELS for r in revisions for mode in modes]
    with ThreadPoolExecutor(max_workers=4 if args.audit else len(jobs)) as pool:
        list(pool.map(worker, jobs))
