"""Recompute the paper's numbers from results/ and fail if the text says something else."""
import json
import pathlib
from math import comb
from statistics import median

HERE = pathlib.Path(__file__).resolve().parent
read = lambda n: json.loads((HERE.parent / "results" / n).read_text(encoding="utf8"))
tex = " ".join((HERE / "main.tex").read_text(encoding="utf8").split())
DO, SI, SW = read("dose.json")["summary"], read("size.json"), read("swap.json")["summary"]
PICK = read("swap.json")["picks"]
UN = read("unshielded.json")
P4 = PICK["Qwen3 4B Q4"]
S, W, C, F = read("survey.json"), read("wording.json")["summary"], read("cost.json")["summary"], read("cost_fit.json")
Q, L, G, H = S["accuracy"]
T = {t["label"]: t for t in S["tokenizers"]}
ko = lambda t: t["lcr"]["kor_Hang"][0]
new = [t for t in T.values() if t["date"] >= "2024"]
by = lambda o: [ko(t) for t in new if t["origin"] == o]
plain = [t["nfd_mult"]["kor_Hang"][0] for t in T.values() if "same_as" in t and not t["nfd_same"]]
pc = lambda x: f"{100 * x:.1f}"
acc = lambda m, c: pc(S["accuracy"][m]["accuracy"][c][0]) + r"\%"
alt = lambda m, c: pc(W[m]["accuracy"][c][0]) + r"\%"
drop = lambda v: f"{pc(v[0])} [{pc(v[1])}, {pc(v[2])}]"
served = lambda m: W[m]["served_tokenizer"]["nfd"]
grow = lambda m: S["accuracy"][m]["tokens"]["ko_nfd"] / S["accuracy"][m]["tokens"]["ko"]
gpt = T["GPT-4o (o200k)"]["tokens"]["eng_Latn"]
read_time = [C[m]["conditions"]["ko"]["read_time_ratio"][0] for m in C]
tokens = [C[m]["conditions"]["ko"]["token_ratio"][0] for m in C]
mid = [v["median_paired_time_ratio"]["ko"] for v in F.values()]
assert all(a < b for a, b in zip(mid, tokens))
share = lambda r, c: f"{100 * r['most_common_pick_share'][c]:.0f}\\%"
fixed = [v["fixed_ms_per_request"][0] / 1000 for v in F.values()]
nfd_time = lambda m: "{:.2f} times [{:.2f}, {:.2f}]".format(*C[m]["conditions"]["ko_nfd"]["read_time_ratio"])


def rank_correlation():
    t = [t for t in T.values() if "same_as" in t and not t["nfd_same"]]
    rank = lambda v: [sorted(v).index(x) for x in v]
    a, b = rank([ko(x) for x in t]), rank([x["nfd_mult"]["kor_Hang"][0] for x in t])
    n, m = len(t), (len(t) - 1) / 2
    return sum((x - m) * (y - m) for x, y in zip(a, b)) / (n * (n * n - 1) / 12)


def paired(p, form):
    """Questions won and lost by giving the right passage, and the exact McNemar p value."""
    d = [(r == t) - (w == t) for r, w, t in zip(p["right_" + form], p["wrong_" + form], p["truth"])]
    won, lost = d.count(1), d.count(-1)
    return won, lost, min(1, 2 * sum(comb(won + lost, k) for k in range(min(won, lost) + 1)) / 2 ** (won + lost))


def unshielded():
    p1 = lambda x: f"{100 * x:.1f}" if round(100 * x, 1) >= 0 else f"$-{-100 * x:.1f}$"
    est = lambda v: f"{p1(v[0])} [{p1(v[1])}, {p1(v[2])}]"
    out = [f"& {name} & {p1(s['accuracy']['right_' + f][0])}\\% & {p1(s['accuracy']['wrong_' + f][0])}\\% & {est(s['right_minus_wrong'][f])}"
           for s in UN["summary"].values() for f, name in (("nfc", "composed"), ("nfd", "decomposed"))]
    big, small = (UN["summary"][f"Gemma 3 {n}B Q4"] for n in (4, 1))
    won, lost, p = paired(UN["picks"]["Gemma 3 4B Q4"], "nfd")
    c, d = big["right_minus_wrong"]["nfc"], big["right_minus_wrong"]["nfd"]
    assert big["verdict"] == "some content is read"
    return out + [f"was {p1(c[0])} points [{p1(c[1])}, {p1(c[2])}] composed and {est(d)} decomposed", f"gained {won} questions and lost {lost}", f"$p={p:.3f}$",
                  f"{p1(big['content_lost'][0])} points [{p1(big['content_lost'][1])}, {p1(big['content_lost'][2])}] of the benefit",
                  f"retained a small advantage of {p1(d[0])} points [{p1(d[1])}, {p1(d[2])}], against {p1(c[0])} composed", f"{big['n']} questions from {big['passages']} passages",
                  f"With 1B the same differences were {est(small['right_minus_wrong']['nfc'])} and {est(small['right_minus_wrong']['nfd'])}"]


def reading():
    p1 = lambda x: f"{100 * x:.1f}" if round(100 * x, 1) >= 0 else f"$-{-100 * x:.1f}$"
    iv = lambda v: f"[{p1(v[1])}, {p1(v[2])}]"
    size = SI["summary"]
    small, big, hc = size["Qwen3 0.6B Q4"], size["Qwen3 4B Q4"], size[H]
    a = lambda m, c: p1(DO[m]["accuracy"]["words_" + c][0]) + r"\%"
    drop = lambda m, c: DO[m]["drop_from_d0"]["words_" + c]
    est = lambda v: f"{p1(v[0])} {iv(v)}"
    two = lambda c: " and ".join(est(DO[m]["drop_from_d0"][c]) for m in (H, G))
    share = lambda m: "{:.2f} [{:.2f}, {:.2f}]".format(*SI["trend"]["share_of_passage_benefit_lost"][m])
    change = SI["trend"]["change_in_drop"]
    floor = [s["accuracy"]["none"][0] for s in size.values()] + [s["accuracy"][f + "_none"][0] for s in DO.values() for f in ("letter", "words")]
    whole = [W[Q]["accuracy"]["ko_raw_nfd"][0], *(S["accuracy"][m]["accuracy"]["ko_nfd"][0] for m in (L, G))]
    rows, big_swap = [], SW["Qwen3 4B Q4"]
    for s in SW.values():
        for form, name in (("nfc", "composed"), ("nfd", "decomposed")):
            rows.append(f"& {name} & {p1(s['accuracy']['right_' + form][0])}\\% & {p1(s['accuracy']['wrong_' + form][0])}\\% & {p1(s['right_minus_wrong'][form][0])} {iv(s['right_minus_wrong'][form])}")
    rest = [SW[H]["right_minus_wrong"], big_swap["right_minus_wrong"]]
    assert all(DO[m]["d100_minus_none"]["words"][0] < 0 for m in DO) and abs(rank_correlation() + .54) < .005
    assert all(s["pad_minus_d100"][1] > 0 for s in size.values())
    unseen = [100 * sum((r == t) - (w == t) for r, w, t in list(zip(P4["right_nfd"], P4["wrong_nfd"], P4["truth"]))[198:]) / 102]
    changed = sum(x != y for m in SW for a, b in (("right_nfc", "d0"), ("right_nfd", "d100")) for x, y in zip(PICK[m][a], SI["picks"][m][b]))
    return [
        *rows, "in {} (HyperCLOVA X) and {} (Qwen3 4B) of 300 questions".format(*(sum(x != y for x, y in zip(PICK[m]["right_nfd"], PICK[m]["wrong_nfd"])) for m in SW)),
        f"({changed} of the 1,200 repeated answers changed)", f"for decomposed text is {unseen[0]:.1f} points",
        f"is {p1(rest[0]['nfd'][0])} points {iv(rest[0]['nfd'])} in HyperCLOVA X and {p1(rest[1]['nfd'][0])} {iv(rest[1]['nfd'])} in Qwen3 4B, against {p1(rest[0]['nfc'][0])} and {p1(rest[1]['nfc'][0])} points",
        f"is {p1(SW[H]['content_lost'][0])} points {iv(SW[H]['content_lost'])} for HyperCLOVA X, the primary comparison, and {p1(big_swap['content_lost'][0])} {iv(big_swap['content_lost'])} for Qwen3 4B",
        f"at most {p1(rest[0]['nfd'][2])} and {p1(rest[1]['nfd'][2])} points",
        f"cost {p1(SW[H]['right_nfc_minus_side'][0])} points {iv(SW[H]['right_nfc_minus_side'])} in HyperCLOVA X and {p1(big_swap['right_nfc_minus_side'][0])} {iv(big_swap['right_nfc_minus_side'])} in Qwen3 4B",
        f"scored {p1(SW[H]['accuracy']['wrong_nfc'][0])}\\% with a wrong passage and {p1(hc['accuracy']['none'][0])}\\% with none",
        f"falls to between {p1(min(whole))}\\% and {p1(max(whole))}\\%", f"answer {100 * min(floor):.0f}\\% to {100 * max(floor):.0f}\\% of the questions without",
        f"HyperCLOVA X scored {a(H, 'd0')} with a composed passage, {a(H, 'd100')} with a decomposed one and {a(H, 'none')} with none",
        f"is {p1(drop(H, 'd100')[0])} points {iv(drop(H, 'd100'))}, and decomposed minus none is {p1(DO[H]['d100_minus_none']['words'][0])} {iv(DO[H]['d100_minus_none']['words'])}",
        f"Gemma 3 gave {a(G, 'd0')}, {a(G, 'd100')} and {a(G, 'none')}, a drop of {p1(drop(G, 'd100')[0])} points {iv(drop(G, 'd100'))}",
        f"the drop was {p1(drop(H, 'd25')[0])} points {iv(drop(H, 'd25'))} for HyperCLOVA X and {p1(drop(G, 'd25')[0])} {iv(drop(G, 'd25'))} for Gemma 3",
        f"up to {p1(drop(H, 'd5')[2])} and {p1(drop(G, 'd5')[2])} points",
        f"at 25\\% was {two('letter_d25')}, and at 5\\% it was {two('letter_d5')}",
        f"Decomposed minus none is {p1(DO[G]['d100_minus_none']['words'][0])} {iv(DO[G]['d100_minus_none']['words'])} for Gemma 3",
        f"scored only {alt(Q, 'ko_text')} in words", f"at 1.7B, {est(size['Qwen3 1.7B Q4']['d0_minus']['pad'])}, or in HyperCLOVA X, {est(hc['d0_minus']['pad'])}", f"was {share('Qwen3 0.6B Q4')} at 0.6B and {share('Qwen3 4B Q4')} at 4B",
        f"grew from {p1(small['d0_minus']['d100'][0])} to {p1(big['d0_minus']['d100'][0])}, a change of {p1(change[0])} {iv(change)}",
        f"by {p1(big['pad_minus_d100'][0])} points {iv(big['pad_minus_d100'])} at 4B and {p1(hc['pad_minus_d100'][0])} {iv(hc['pad_minus_d100'])} for HyperCLOVA X",
        f"cost {p1(big['d0_minus']['pad'][0])} points {iv(big['d0_minus']['pad'])} at 4B and {p1(small['d0_minus']['pad'][0])} {iv(small['d0_minus']['pad'])} at 0.6B",
    ]


expected = [
    f"Across {len(new)} tokenizers released since 2024, Korean takes {min(map(ko, new)):.2f} to {max(map(ko, new)):.2f} times",
    f"among all {len(T)} tokenizers, including older ones, the {len(plain)} distinct ones that do not recompose Hangul need {min(plain):.1f} to {max(plain):.1f} times",
    f"count tokens for {len(T)} tokenizers, {len(by('korea'))} of them from Korean developers", f"which leaves {S['summary']['n_unique']}",
    f"{median(by('global')):.2f} for the {len(by('global'))} from other developers and {median(by('korea')):.2f} for the {len(by('korea'))} from Korean",
    f"it is {median({round(x, 9) for x in by('korea')}):.2f} over distinct tokenizers", f"is {S['summary']['median_lcr_ko']['since_2024']:.2f}.",
    f"A.X uses {100 * (T['A.X 4.0']['tokens']['eng_Latn'] / gpt - 1):.0f}\\% more", f"also {100 * (1 - T['A.X 4.0']['tokens']['kor_Hang'] / gpt):.0f}\\% fewer",
    f"(rank correlation {S['summary']['spearman_flores_vs_ntrex']:.2f})", f"takes {min(plain):.2f} to {max(plain):.2f} times the tokens",
    f"$\\times${served(Q)['served_tokens'] / served(Q)['original_tokens']:.1f} & {alt(Q, 'ko_raw')} & {alt(Q, 'ko_raw_nfd')} & {drop(W[Q]['ko_raw_minus_raw_nfd'])}",
    *[f"$\\times${grow(m):.1f} & {acc(m, 'ko')} & {acc(m, 'ko_nfd')} & {drop(S['accuracy'][m]['ko_minus_nfd'])}" for m in (L, G)],
    f"accuracy falls from {alt(Q, 'ko_raw')} to {alt(Q, 'ko_raw_nfd')}",
    "({} points [{}, {}])".format(*map(pc, W[G]["ko_chat_minus_nfd"])),
    *["from {:,} to {:,}".format(served(m)["original_tokens"], served(m)["served_tokens"]) for m in (Q, H)],
    f"scored {acc(H, 'ko')} in Korean", f"``A'' for {100 * S['accuracy'][H]['most_common_pick_share']['ko']:.0f}\\%",
    f"it scored {alt(H, 'ko_native')}, and {alt(H, 'ko_text')}", f"fell to {alt(L, 'ko_chat')}", f"one letter {100 * W[L]['most_common_pick_share']['ko_chat']:.0f}\\%",
    f"took {min(mid):.2f} to {max(mid):.2f} times the English reading time in the median round, for {min(tokens):.2f} to {max(tokens):.2f} times",
    f"the range is {min(read_time):.2f} to {max(read_time):.2f}", f"{read_time[-1]:.2f} for {tokens[-1]:.2f} times the tokens", "gave {:.2f} [{:.2f}, {:.2f}]".format(*C[H]["conditions"]["ko_nfd"]["read_time_ratio"]),
    f"from {share(W[Q], 'ko_raw')} to {share(W[Q], 'ko_raw_nfd')} for Qwen3, from {share(S['accuracy'][L], 'ko')} to {share(S['accuracy'][L], 'ko_nfd')} for Llama 3.2 and "
    f"from {share(S['accuracy'][G], 'ko')} to {share(S['accuracy'][G], 'ko_nfd')} for Gemma 3",
    f"{nfd_time(L)} in Llama 3.2 and {nfd_time(G)} in Gemma 3", f"fixed cost of {min(fixed):.2f} to {max(fixed):.2f} seconds",
    *reading(), *unshielded(),
]

def compatibility():
    """Recalculate the CPU results and check token evidence before quoting effects."""
    import csv
    import sys

    folder = HERE.parent / "validation" / "nfc30708"
    sys.path.insert(0, str(folder))
    from summarize import BOOT, CELLS, MODELS, SEED, analyze

    def load(name):
        return json.loads((folder / name).read_text(encoding="utf8"))

    with (folder / "paired.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 600 and len(CELLS) == 5
    report, audit = load("accuracy.json"), load("tokenizer_audit.json")
    statements = [f"{len(rows)*len(CELLS):,} forward passes", f"{BOOT:,} question resamples, seed {SEED}"]
    for key, name in (("qwen", "Qwen3 0.6B"), ("hyper", "HyperCLOVA X SEED 0.5B")):
        items = [row for row in rows if row["model"] == key]
        assert [int(x["i"]) for x in items] == list(range(300))
        for row in items:
            for cell in CELLS:
                assert row[cell+"_hit"] in {"0", "1"} and row[cell+"_pick"] in list("ABCD")
            for a, b in [("before_nfc", "after_nfc"), ("before_nfd", "after_nfd"),
                         ("after_nfc", "enabled_nfd")]:
                assert all(row[a+k] == row[b+k] for k in ("_pick", "_hit", "_tokens"))
        stats = analyze(items)
        assert stats == report[key] and audit[key]["weights_sha256"] == MODELS[key]
        for build in ("parent", "pr"):
            for setting in ("ids", "nfc"):
                for form in ("nfc", "nfd"):
                    match = form == "nfc" or (build, setting) == ("pr", "nfc")
                    evidence = audit[key]["conditions"][f"{build}/{setting}/{form}"]
                    assert evidence["hf_matches"] == (300 if match else 0)
                    assert evidence["tokens"] == stats["before_nfc" if match else "before_nfd"]["tokens"]
        effect = stats["before_nfd_to_enabled_nfd"]
        lo, hi = effect["ci95_pp"]
        low = f"$-{abs(lo):.2f}$" if lo < 0 else f"{lo:.2f}"
        interval = f"[{low}, {hi:.2f}]"
        change = effect["delta_pp"]
        unit = "percentage points" if key == "qwen" else "points"
        before, enabled = stats["before_nfd"], stats["enabled_nfd"]
        short = name.split(" 0.")[0].removesuffix(" SEED")
        statements.extend([
            f"{name} & {effect['changes']} & {effect['gains']} & {effect['losses']} & {change:.2f} {interval}",
            f"{name} gained {change:.2f} {unit} {interval}",
            f"{short} used {enabled['tokens']:,} " + ("tokens " if key == "qwen" else "") + f"instead of {before['tokens']:,}",
            f"{short} scored {before['correct']}/300", f"{enabled['correct']}/300",
        ])
        if key == "hyper":
            count = sum(r["enabled_nfd_pick"] == "A" for r in items)
            statements.extend([f"chose A on {count} of 300", f"chose A on {100*count/300:.0f}\\% of items"])
    test = load("results.json")
    assert test["status"] == "PASS" and len(test["rows"]) == 9
    actual = {(r["build"], r["metadata"]): (r["syllables"], r["syllable_matches"]) for r in test["rows"]}
    assert actual == {(b, m): (11172, 11172 if (b, m) == ("pr", "true") else 0)
                      for b in ("b13793", "parent", "pr") for m in ("absent", "false", "true")}
    statements.append(f"all {actual['pr','true'][1]:,} modern Hangul syllables")
    return statements


expected.extend(compatibility())

def position_results():
    """Check the manuscript against all 2,400 archived HyperCLOVA X evaluations."""
    import sys
    folder = HERE.parent / "validation/hyper14"
    sys.path.insert(0, str(folder))
    from analyze import analyze, archived, table

    data = archived()
    results = analyze(data)
    assert results == json.loads((folder / "summary.json").read_text())
    assert table(data) == (folder / "choices.csv").read_text()
    cells = results["cells"]
    checks = [f"{len(data):,} new inferences",
              f"{results['order_checks']['ko_changed']['n']} changed the order",
              "on {} original and {} shuffled items".format(
                  cells["ko_fixed"]["gold_positions"][0], cells["ko_shuffle"]["gold_positions"][0])]
    labels = ["English & Fixed", "English & Shuffled", "Korean & Fixed",
              "Korean & Shuffled", "Korean & Shuffled, raw"]
    for label, c in zip(labels, ["en_fixed","en_shuffle","ko_fixed","ko_shuffle","ko_shuffle_raw"]):
        r = cells[c]
        checks.append(f"{label} & " + " & ".join(str(x) for x in r["positions"])
                      + f" & {r['correct']} & {r['pct']:.2f}\\%")
    for label, c in zip(["Fixed","Shuffled","Shuffled, raw"], ["text_fixed","text_shuffle","text_shuffle_raw"]):
        r = cells[c]
        checks.append(f"{label} & {r['valid']} & {r['correct']} & {r['pct']:.2f}\\% & "
                      f"{r['status'].get('limit',0)} & {r['mention_correct']}")
    for name in ["en_fixed_to_ko_fixed_A","en_fixed_to_ko_fixed_accuracy","ko_fixed_to_ko_shuffle_accuracy",
                 "ko_shuffle_raw_to_ko_shuffle_accuracy","text_shuffle_raw_to_text_shuffle_accuracy"]:
        e = results["effects"][name]
        checks.append(f"{{{e['delta']:.2f}}}{{{e['ci'][0]:.2f}}}{{{e['ci'][1]:.2f}}}")
    checks.extend([
        f"from {cells['ko_shuffle_raw']['pct']:.2f}\\% to {cells['ko_shuffle']['pct']:.2f}\\%",
        "same content was selected in {} pairs with English labels and {} with Korean labels".format(
            results["order_checks"]["en_changed"]["same_content"], results["order_checks"]["ko_changed"]["same_content"]),
        "in {} of 224 pairs, compared with {} of 224".format(
            results["order_checks"]["en_first_moved"]["same_content"], results["order_checks"]["ko_first_moved"]["same_content"]),
        "Of these {} and {} exact matches, {} and {} respectively".format(
            cells["text_fixed"]["valid"], cells["text_shuffle"]["valid"], cells["text_fixed"]["first"], cells["text_shuffle"]["first"]),
    ])
    return checks


expected.extend(position_results())
wrong = [e for e in expected if e not in tex]
assert not wrong, "\n".join(wrong)
assert all(W[m]["served_tokenizer"]["nfc_first_restores"] == 300 for m in W) and served(Q)["identical_prompts"] == served(H)["identical_prompts"] == 0
print(len(expected), "statements match results/ and validation/")
