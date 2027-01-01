"""Figures from results/. Regenerate: uv run --locked python figs/make.py"""
import json
import os
import pathlib
import sys

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # no build date in the files
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "ktc"
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from orx_figstyle import BASELINE, PALETTE, TEXT, WIDE, figure_grid, panel_labels, save, use_style  # noqa: E402

ORIGIN = {"korea": (PALETTE["orange"], "s", "Korean developer"), "global": (PALETTE["blue"], "o", "Other developer")}
COND = {"en": ("English", BASELINE, "D"), "ko": ("Korean", PALETTE["blue"], "o"), "ko_nfd": ("Korean, decomposed", PALETTE["red"], "X"),
        "ja": ("Japanese", PALETTE["green"], "^"), "zh": ("Chinese", PALETTE["purple"], "v"), "ar": ("Arabic", PALETTE["orange"], "s")}


def tokens(survey):
    rows = sorted((t for t in survey["tokenizers"] if "same_as" in t), key=lambda t: t["lcr"]["kor_Hang"][0])
    fig, (a, b) = figure_grid(1, 2, width=WIDE, ratio=0.6, sharey=True)
    for ax, key in ((a, "lcr"), (b, "nfd_mult")):
        for o, (color, mark, name) in ORIGIN.items():
            at = [(i, t[key]["kor_Hang"]) for i, t in enumerate(rows) if t["origin"] == o]
            ax.errorbar([v[0] for _, v in at], [i for i, _ in at], xerr=[[v[0] - v[1] for _, v in at], [v[2] - v[0] for _, v in at]],
                        fmt=mark, color=color, ms=3.5, lw=1, label=name)
        ax.axvline(1, color="black", lw=.7, ls=":")
        ax.grid(axis="x")
        ax.set_xlim(0, None)
    a.set_yticks(range(len(rows)), [" / ".join([t["label"], *t["same_as"]]) + f" ({min([t['date']] + [u['date'] for u in survey['tokenizers'] if u['label'] in t['same_as']])[:4]})"
                                    for t in rows])
    a.set_ylim(-.7, len(rows) - .3)
    a.set_ylabel("Tokenizer and first release year")
    a.set_xlabel("Korean / English tokens")
    b.set_xlabel("Korean tokens, NFD / NFC")
    a.legend(loc="lower right")
    panel_labels([a, b])
    save(fig, str(HERE / "tokens"))


def dots(ax, x, v, color, mark, **k):
    v = [[100 * y for y in u] for u in v]
    ax.errorbar(x, [u[0] for u in v], [[u[0] - u[1] for u in v], [u[2] - u[0] for u in v]], fmt=mark, color=color, ms=4, lw=1, **k)


def accuracy(survey, wording):
    fig, (a, b) = figure_grid(1, 2, width=WIDE, ratio=0.42, sharey=True, gridspec_kw={"width_ratios": [1, 1.35]})
    acc = lambda m: survey["accuracy"][m]["accuracy"]
    alt = lambda m: wording[m]["accuracy"]
    pairs = [("Qwen3\n(0.6B)", alt("Qwen3 0.6B")["ko_raw"], alt("Qwen3 0.6B")["ko_raw_nfd"]),
             ("Llama 3.2", acc("Llama 3.2 1B")["ko"], acc("Llama 3.2 1B")["ko_nfd"]),
             ("Gemma 3", acc("Gemma 3 1B")["ko"], acc("Gemma 3 1B")["ko_nfd"]),
             ("Gemma 3\n(chat)", alt("Gemma 3 1B")["ko_chat"], alt("Gemma 3 1B")["ko_chat_nfd"])]
    x = range(len(pairs))
    dots(a, [i - .1 for i in x], [q[1] for q in pairs], COND["ko"][1], "o", label="Composed (NFC)")
    dots(a, [i + .1 for i in x], [q[2] for q in pairs], COND["ko_nfd"][1], "X", label="Decomposed (NFD)")
    a.set_xticks(x, [q[0] for q in pairs])
    a.set_ylabel("Korean questions answered correctly (%)")
    a.legend(loc="upper left")
    models = list(survey["accuracy"])
    kinds = [("English scaffold", lambda m: acc(m)["ko"], COND["ko"][1], "o"), ("Korean scaffold", lambda m: alt(m)["ko_native"], PALETTE["green"], "^"),
             ("Chat template", lambda m: alt(m)["ko_chat"], PALETTE["purple"], "v"), ("Answer in words", lambda m: alt(m).get("ko_text"), PALETTE["orange"], "s")]
    for k, (name, get, color, mark) in enumerate(kinds):
        at = [(i, get(m)) for i, m in enumerate(models) if get(m)]
        dots(b, [i + .15 * (k - 1.5) for i, _ in at], [v for _, v in at], color, mark, label=name)
    b.set_xticks(range(len(models)), [m.replace(" SEED 0.5B", "").rsplit(" ", 1)[0] if m.startswith(("Qwen", "Llama", "Gemma")) else "HyperCLOVA X" for m in models])
    b.legend(loc="upper left", ncols=2)
    for ax in (a, b):
        ax.axhline(25, color="black", lw=.7, ls=":")
        ax.set_ylim(0, 85)
    panel_labels([a, b])
    save(fig, str(HERE / "accuracy"))


def cost(res):
    from matplotlib.lines import Line2D
    fig, axes = figure_grid(1, 2, width=TEXT, ratio=0.5)
    marks = dict(zip(res, "os^D"))
    for ax, key, label in zip(axes, ("read", "write"), ("Reading", "Writing")):
        for m, r in res.items():
            for c, (_, color, _) in COND.items():
                if c != "en":
                    x, v = r["conditions"][c]["token_ratio"][0], r["conditions"][c][f"{key}_time_ratio"]
                    ax.errorbar([x], [v[0]], [[v[0] - v[1]], [v[2] - v[0]]], fmt=marks[m], color=color, ms=3.5, lw=.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        lim = [.85, 15]
        ax.plot(lim, lim, color="black", lw=.7, ls=":")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 5, 10]))
            axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Tokens relative to English")
        ax.set_ylabel(f"{label} time relative to English")
    dot = lambda m, c, s: Line2D([], [], marker=m, ls="", ms=4, color=c, label=s)
    axes[0].legend(handles=[dot("o", v[1], v[0]) for c, v in COND.items() if c != "en"], loc="upper left")
    axes[1].legend(handles=[dot(k, BASELINE, m) for m, k in marks.items()], loc="upper left")
    panel_labels(axes)
    save(fig, str(HERE / "cost"))


def reading(dose, size):
    fig, (a, b) = figure_grid(1, 2, width=WIDE, ratio=0.42, sharey=True, gridspec_kw={"width_ratios": [1, 1.1]})
    for k, (m, color, mark) in enumerate((("HyperCLOVA X SEED 0.5B", PALETTE["orange"], "s"), ("Gemma 3 1B", PALETTE["blue"], "o"))):
        v = [dose[m]["accuracy"]["words_" + c] for c in ("d0", "d5", "d25", "d100", "none")]
        dots(a, [i + .12 * (2 * k - 1) for i in range(5)], v, color, mark, label=m.replace(" SEED 0.5B", " 0.5B"))
    a.set_xticks(range(5), ["0%", "5%", "25%", "100%", "No\npassage"])
    a.set_xlabel("Words of the passage decomposed")
    a.set_ylabel("Korean questions answered correctly (%)")
    models = [m for m in size if m.startswith("Qwen3")]
    kinds = (("d0", "Composed", PALETTE["blue"], "o"), ("pad", "Composed, padded to equal length", PALETTE["green"], "^"),
             ("d100", "Decomposed", PALETTE["red"], "X"), ("none", "No passage", BASELINE, "D"))
    for k, (c, name, color, mark) in enumerate(kinds):
        dots(b, [i + .15 * (k - 1.5) for i in range(len(models))], [size[m]["accuracy"][c] for m in models], color, mark, label=name)
    b.set_xticks(range(len(models)), [m.replace("Qwen3 ", "").replace(" Q4", "") for m in models])
    b.set_xlabel("Qwen3 model size (parameters)")
    for ax in (a, b):
        ax.axhline(25, color="black", lw=.7, ls=":")
        ax.set_ylim(0, 100)
        ax.legend(loc="upper left")
    panel_labels([a, b])
    save(fig, str(HERE / "reading"))


def compatibility(report):
    """CPU measurements only. Repeated conditions share the same items."""
    import matplotlib.pyplot as plt
    models = [("qwen", "Qwen3 0.6B"), ("hyper", "HyperCLOVA X SEED 0.5B")]
    states = [("before_nfd", "Parent", "#87939c"), ("after_nfd", "Patch alone", "#425563"),
              ("enabled_nfd", "Patch + NFC", PALETTE["blue"])]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.92), sharey=True)
    fig.subplots_adjust(left=.211, right=.978, wspace=.15, bottom=.19, top=.86)
    for j, (ax, key, title, maximum) in enumerate(zip(
            axes, ("tokens", "accuracy_pct"),
            ("(a)   Prompt length", "(b)   Letter-choice accuracy"), (600000, 62))):
        ax.set_title(title, loc="left", weight="bold", pad=9, fontsize=8.5)
        ax.set_xlabel("Correct answers (%)" if j else "Input tokens across 300 prompts")
        ax.set_xlim(0, maximum)
        ax.set_ylim(-.63, 7.55)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#cad2d6", lw=.45)
        if j:
            ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
            ax.axvline(25, color="#777777", lw=.7, ls=":", zorder=1)
        else:
            ax.set_xticks([0, 100000, 200000, 300000, 400000, 500000],
                          ["0", "100k", "200k", "300k", "400k", "500k"])
        for group, (model, label) in enumerate(models):
            y0 = 6.05 - 4.12 * group
            ax.axhspan(y0 + .55, y0 + 1.4, color="#eff3f5", zorder=2)
            if j == 0:
                ax.text(-.375, y0 + .96, label, weight="bold", va="center", transform=ax.get_yaxis_transform(),
                        fontsize=8.4, color="#193746")
            for k, (condition, name, color) in enumerate(states):
                y = y0 - k * .92
                value = report[model][condition][key]
                ax.barh(y, value, height=.56, color=color)
                if j == 0:
                    ax.text(-.04, y, name, va="center", ha="right", transform=ax.get_yaxis_transform(), fontsize=8)
                number = f"{value:.2f}%" if j else f"{value:,}"
                ax.text(value + maximum * .018, y, number, va="center", fontsize=7.6,
                        weight="bold" if k == 2 else "normal", color="#143449",
                        bbox=dict(facecolor="white", edgecolor="none", pad=.45))
    axes[0].set_ylabel("Model and runtime", labelpad=77)
    save(fig, str(HERE / "compatibility"))

    fig, ax = plt.subplots(figsize=(WIDE, 1.78))
    fig.subplots_adjust(left=.25, right=.74, top=.82, bottom=.32)
    ax.set_xlim(-6, 33)
    ax.set_ylim(-.52, 1.52)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Change in accuracy (percentage points)")
    ax.axvline(0, ls=":", color="#363f48", lw=.9)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([1, 0], [label for _, label in models], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.text(1.02, 1.04, "Estimate  [95% interval]", transform=ax.transAxes, weight="bold", fontsize=8)
    for i, (model, _) in enumerate(models):
        result = report[model]["before_nfd_to_enabled_nfd"]
        value = result["delta_pp"]
        lo, hi = result["ci95_pp"]
        ax.errorbar(value, 1-i, xerr=[[value-lo], [hi-value]], color=PALETTE["blue"],
                    fmt="o", ms=5, lw=1.6, capsize=3)
        ax.text(1.02, 1-i, f"{value:+.2f}  [{lo:.2f}, {hi:.2f}]", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8)
    save(fig, str(HERE / "paired_effect"))


def position_study(report):
    """Plot displayed positions separately from answer correctness."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    values = report["cells"]
    rows = ["en_fixed", "en_shuffle", "ko_fixed", "ko_shuffle", "ko_shuffle_raw"]
    labels = ["English · fixed", "English · shuffled", "Korean · fixed",
              "Korean · shuffled", "Korean · raw NFD"]
    fig, (a,b) = plt.subplots(1, 2, figsize=(WIDE, 2.58), sharey=True,
                               gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=.215, right=.98, top=.73, bottom=.21, wspace=.12)
    positions = [4.5,3.5,2.25,1.25,0]
    colors = ["#005C92","#52A8BB","#E69F43","#CDD7DC"]
    for y, key in zip(positions, rows):
        left = 0
        r = values[key]
        for k, n in enumerate(r["positions"]):
            a.barh(y, n, left=left, height=.69, color=colors[k], edgecolor="white", lw=.45)
            if n >= 28:
                a.text(left+n/2, y, str(n), ha="center", va="center", fontsize=7.2,
                       color="white" if k==0 else "#102C3E", weight="bold" if k==0 else "normal")
            left += n
        b.barh(y, r["pct"], height=.54, color="#244759")
        b.text(r["pct"]+1.4, y, f'{r["pct"]:.1f}%', va="center", fontsize=7.5, color="#132D40")
    a.set_yticks(positions, labels, fontsize=7.2)
    a.tick_params(axis="y", length=0)
    a.set_ylabel("Prompt and order", fontsize=7.5)
    a.set_xlim(0,300)
    a.set_xticks([0,75,150,225,300])
    a.set_xlabel("Displayed choices (count)")
    a.legend(handles=[Patch(color=x, label=k) for k,x in zip("ABCD",colors)], loc="lower left",
             ncols=4, bbox_to_anchor=(0,1.0), borderaxespad=0, columnspacing=1.0)
    b.spines["left"].set_visible(False)
    b.grid(False)
    a.grid(False)
    b.tick_params(axis="y", length=0)
    b.set_xlim(0,max(75, max(values[k]["pct"] for k in rows)+19))
    b.set_xticks([0,25,50,75])
    b.axvline(25, color="#999999", linestyle=":", lw=.9, zorder=0)
    b.set_xlabel("Correct answers (%)")
    for ax, title in zip((a,b), ["(a)   Position selected", "(b)   Letter accuracy"]):
        ax.text(0,1.32,title,transform=ax.transAxes,fontsize=8.7,weight="bold",va="bottom")
    save(fig, str(HERE / "positions"))

    fig, ax = plt.subplots(figsize=(WIDE, 2.16))
    fig.subplots_adjust(left=.234, right=.972, top=.76, bottom=.25)
    rows = ["text_fixed","text_shuffle","text_shuffle_raw"]
    colors = ["#006891","#E6A444","#DBE3E7"]
    for y, key in zip([2,1,0],rows):
        r = values[key]
        left = 0
        for j, n in enumerate([r["correct"],r["valid"]-r["correct"],300-r["valid"]]):
            ax.barh(y,n,left=left,height=.61,color=colors[j],edgecolor="white",lw=.6)
            if n>=18:
                ax.text(left+n/2,y,str(n),ha="center",va="center",fontsize=8,weight="bold",
                        color="white" if j==0 else "#132D40")
            left+=n
    ax.set_yticks([2,1,0],["Fixed · NFC on","Shuffled · NFC on","Shuffled · raw NFD"],fontsize=7.5)
    ax.set_xlabel("Unrestricted Korean responses (count)")
    ax.grid(False)
    ax.set_xlim(0,300)
    ax.set_xticks([0,50,100,150,200,250,300])
    ax.tick_params(axis="y",length=0)
    ax.legend(handles=[Patch(color=x,label=k) for k,x in zip(["Exact, correct","Exact, incorrect","No unique exact match"],colors)],
              ncols=3,loc="lower left",bbox_to_anchor=(0,1.05),borderaxespad=0,columnspacing=1)
    save(fig, str(HERE / "generation"))


if __name__ == "__main__":
    read = lambda n: json.loads((HERE.parent / "results" / n).read_text(encoding="utf8"))
    use_style()
    # Embed TrueType outlines consistently across systems, including Linux with Nimbus OTF.
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    s = read("survey.json")
    tokens(s)
    accuracy(s, read("wording.json")["summary"])
    cost(read("cost.json")["summary"])
    reading(read("dose.json")["summary"], read("size.json")["summary"])
    compatibility(json.loads((HERE.parent / "validation/nfc30708/accuracy.json").read_text()))
    position_study(json.loads((HERE.parent / "validation/hyper14/summary.json").read_text()))
