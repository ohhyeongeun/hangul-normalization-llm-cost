"""Recompute the paper's numbers from results/ and fail if the text says something else."""
import json
import pathlib
from statistics import median

HERE = pathlib.Path(__file__).resolve().parent
read = lambda n: json.loads((HERE.parent / "results" / n).read_text(encoding="utf8"))
tex = " ".join((HERE / "main.tex").read_text(encoding="utf8").split())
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

expected = [
    f"Across {len(new)} tokenizers released since 2024, Korean takes {min(map(ko, new)):.2f} to {max(map(ko, new)):.2f} times",
    f"in the {len(plain)} distinct tokenizers that do not recompose it, it takes {min(plain):.1f} to {max(plain):.1f} times",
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
]
wrong = [e for e in expected if e not in tex]
assert not wrong, "\n".join(wrong)
assert all(W[m]["served_tokenizer"]["nfc_first_restores"] == 300 for m in W) and served(Q)["identical_prompts"] == served(H)["identical_prompts"] == 0
print(len(expected), "statements match results/")
