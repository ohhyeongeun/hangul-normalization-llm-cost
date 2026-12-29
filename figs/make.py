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
    pairs = [("Qwen3\n(plain text)", alt("Qwen3 0.6B")["ko_raw"], alt("Qwen3 0.6B")["ko_raw_nfd"]),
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


if __name__ == "__main__":
    read = lambda n: json.loads((HERE.parent / "results" / n).read_text(encoding="utf8"))
    use_style()
    s = read("survey.json")
    tokens(s)
    accuracy(s, read("wording.json")["summary"])
    cost(read("cost.json")["summary"])
    reading(read("dose.json")["summary"], read("size.json")["summary"])
