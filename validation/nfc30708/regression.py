"""Pinned Qwen2 BPE regression matrix. Only the fixture is copied, never a weight file."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unicodedata as ud

from repro import tokenize

SHA = "44c2f46b715f585c6ab513970e8a006bfa5badd6108560054921cf598d154d8c"
KEY = b"tokenizer.ggml.normalizer.nfc"
SPECIAL = "<|im_start|>"
CASES = {
    "word": "\ud55c\uae00",
    "lv": "\uac00",
    "lvt": "\uac01",
    "last": "\ud7a3",
    "sentence": "\ud55c\uad6d\uc5b4 AI \ube44\uc6a9\uc740 3.1\ubc30\uc778\uac00\uc694?",
    "accent": "caf\u00e9 / \uc11c\uc6b8",
    "special": "\ud55c" + SPECIAL + "\uae00",
    "partial": "\ud55c\uae00",
    "lv_plus_t": "\uac01",
    "boundary": "\u1112" + SPECIAL + "\u1161\u11ab",
    "compat": "\u314e\u314f\u3134\u3131\u3161\u3139",
    "ascii": "AI 2027",
}
RAW = {"partial": "\ud55c\u1100\u1173\u11af", "lv_plus_t": "\uac00\u11a8"}


def check(ok, label):
    if not ok:
        raise AssertionError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixtures(path, tmp):
    check(path.stat().st_size == 5928681, "expected the pinned vocab-only fixture")
    raw = path.read_bytes()
    check(digest(raw) == SHA, "unexpected Qwen2 fixture hash")
    check(struct.unpack("<4sIQQ", raw[:24]) == (b"GGUF", 3, 0, 20), "GGUF header")
    result = {"absent": path}
    for value in (False, True):
        # This exact, tensor-free GGUF ends at the last KV. Type 7 is BOOL.
        record = struct.pack("<Q", len(KEY)) + KEY + struct.pack("<I?", 7, value)
        name = str(value).lower()
        copy = tmp / (name + ".gguf")
        copy.write_bytes(raw[:16] + struct.pack("<Q", 21) + raw[24:] + record)
        result[name] = copy
    return result


def regression(model, probes):
    texts = []
    for name, nfc in CASES.items():
        raw = RAW.get(name, ud.normalize("NFD", nfc))
        fixed = ud.normalize("NFC", raw)
        check(fixed == nfc, name + " invalid vector")
        texts.extend((nfc, raw, fixed))
    start = len(texts)
    for cp in range(0xac00, 0xd7a4):
        texts.extend((chr(cp), ud.normalize("NFD", chr(cp))))

    baseline = None
    results = []
    with TemporaryDirectory() as temp:
        models = fixtures(model, Path(temp))
        for label, exe in zip(("b13793", "parent", "pr"), probes, strict=True):
            for state, path in models.items():
                tag = label + "/" + state
                enabled = label == "pr" and state == "true"
                info, ids = tokenize(exe, path, texts)
                check(info == dict(metadata=state, loaded_nfc=state == "true", pre="qwen2"), tag + " metadata")
                if baseline is None:
                    baseline = ids
                checks = {}
                for index, name in enumerate(CASES):
                    offset = 3 * index
                    a, b, c = ids[offset:offset + 3]
                    expect_match = enabled or texts[offset] == texts[offset + 1]
                    check(a == c == baseline[offset], tag + " client repair " + name)
                    check((a == b) == expect_match, tag + " equality " + name)
                    check(b == (a if enabled else baseline[offset + 1]), tag + " raw " + name)
                    checks[name] = {"nfc": a, "raw": b, "client_nfc": c}
                check(ids[0] == [23573, 83291], tag + " NFC anchor")
                check(enabled or ids[1] == [146073, 146679, 147245, 146312, 147496, 147402], tag + " NFD anchor")
                check(checks["special"]["nfc"] == [23573, 151644, 83291], tag + " special")
                check(checks["boundary"]["raw"] == [146073, 151644, 146679, 147245], tag + " boundary")
                check(checks["compat"]["raw"] == [144030, 145928, 145089, 145017, 144724, 145442], tag + " compat")
                composed, decomposed = ids[start::2], ids[start + 1::2]
                matches = sum(a == b for a, b in zip(composed, decomposed, strict=True))
                check(len(composed) == 11172 and composed == baseline[start::2], tag + " syllable NFC")
                check(decomposed == (composed if enabled else baseline[start + 1::2]), tag + " syllable NFD")
                check(matches == (11172 if enabled else 0), tag + " syllable matches")
                results.append(dict(build=label, **info, fixture_sha256=digest(path.read_bytes()),
                                    probe_sha256=digest(Path(exe).read_bytes()), cases=checks,
                                    syllable_matches=matches, syllables=len(composed),
                                    ids_sha256=digest(json.dumps(ids, separators=(",", ":")).encode())))
                print(tag, matches, "/ 11172", file=sys.stderr)
        check(digest(model.read_bytes()) == SHA, "original changed")
    return dict(status="PASS", python=sys.version.split()[0], unicode=ud.unidata_version,
                add_special=False, parse_special=True, named_cases=len(CASES), rows=results)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: python3 regression.py VOCAB.gguf ./old_probe ./base_probe ./head_probe")
    print(json.dumps(regression(Path(sys.argv[1]), sys.argv[2:]), indent=2))
