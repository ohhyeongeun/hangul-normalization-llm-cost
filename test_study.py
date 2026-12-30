import numpy as np

from data import belebele, compat_jamo, nfc, nfd
from run_survey import spearman
from survey import ratio_ci


def test_hangul_forms():
    s = "값이 한글 ABC"
    assert compat_jamo(s) == "ㄱㅏㅄㅇㅣ ㅎㅏㄴㄱㅡㄹ ABC"
    assert len(nfd("한글")) == 6 and nfc(nfd(s)) == s
    every = "".join(map(chr, range(0xAC00, 0xD7A4)))
    assert len(compat_jamo(every)) == len(nfd(every))  # both use one code point per jamo


def test_ratio_and_interval():
    rng = np.random.default_rng(0)
    d, groups = rng.integers(10, 40, 600), np.repeat(np.arange(200), 3)
    assert np.allclose(ratio_ci(2 * d, d, groups, 1), 2)
    _, lo, hi = ratio_ci(rng.poisson(1.5 * d), d, groups, 1)
    assert lo < 1.5 < hi and hi - lo < .1


def test_spearman():
    assert abs(spearman([1, 2, 3, 4], [1, 8, 27, 64]) - 1) < 1e-12
    assert abs(spearman([1, 1, 2, 3], [4, 4, 3, 1]) + 1) < 1e-12


def test_questions_line_up():
    s = belebele(["eng_Latn", "kor_Hang"])
    a, b = s["eng_Latn"], s["kor_Hang"]
    assert len(a) == 300 == len({r["link"] for r in a})
    assert all((x["link"], x["question_number"], x["correct_answer_num"]) == (y["link"], y["question_number"], y["correct_answer_num"]) for x, y in zip(a, b))


def test_doses_nest_and_look_the_same():
    from dose import decompose
    s = "나는 어제 서울에서 ABC 책을 두 권 샀다"
    parts = [decompose(s, d, "x").split(" ") for d in (0, .05, .5, 1)]
    changed = [{i for i, (a, b) in enumerate(zip(p, s.split(" "))) if a != b} for p in parts]
    assert [len(c) for c in changed] == [0, 1, 4, 7] and changed[1] < changed[2] < changed[3]
    assert all(nfc(" ".join(p)) == s for p in parts)


def test_padding_keeps_the_passage_and_hits_the_length():
    from size import pad
    text, others = "지문: 가 나 다\n\n질문: 무엇?", [f"단어{i}" for i in range(50)]
    out = pad(text, "가 나 다", others, 60, len)
    assert " 가 나 다 " in out and out.endswith("질문: 무엇?") and 60 - 6 < len(out) <= 60
    assert pad(text, "가 나 다", others, 5, len) == text  # never shorter than the passage itself


def test_trend_reads_the_drop_from_the_picks():
    from size import trend
    truth = [1] * 100
    small = {"d0": [1] * 60 + [2] * 40, "d100": [1] * 30 + [2] * 70, "none": [1] * 20 + [2] * 80, "pad": truth, "truth": truth}
    t = trend({"Qwen3 0.6B Q4": small, "Qwen3 1.7B Q4": small | {"d100": small["d0"]}})
    assert abs(t["change_in_drop"][0] + .3) < 1e-12 and t["change_in_drop"][2] < 0
    assert abs(t["share_of_passage_benefit_lost"]["Qwen3 0.6B Q4"][0] - .75) < 1e-12


def test_wrong_passages_match_in_length_and_side_text_is_labelled():
    from swap import SIDE, partners, side
    assert partners([10, 50, 12, 48, 11], ["a", "b", "c", "d", "a"]) == [2, 3, 4, 1, 2]
    text = "지문: 가 나 다\n\n질문: 무엇?"
    out = side(text, ["사과"] * 40, 120, len)
    assert out.endswith(text) and out.startswith(SIDE) and nfd("사과") in out and 112 < len(out) <= 120


def test_content_measure():
    from swap import summarise
    k = lambda x: [1] * x + [2] * (100 - x)
    s = summarise({"right_nfc": k(60), "wrong_nfc": k(30), "right_nfd": k(33), "wrong_nfd": k(30), "side": k(60), "truth": [1] * 100})
    assert abs(s["content_lost"][0] - .27) < 1e-9 and abs(s["share_of_content_kept"][0] - .1) < 1e-9


def test_new_questions_are_new():
    from unshielded import new_questions
    rows, used = new_questions(), {r["link"] for r in belebele(["kor_Hang"])["kor_Hang"]}
    assert len(rows) == 300 == len({(r["link"], r["question_number"]) for r in rows})
    assert len({r["link"] for r in rows}) == 188 and not used & {r["link"] for r in rows}
    assert rows == new_questions()


def test_passage_interval_and_reading_rule():
    from unshielded import boot, summarise, verdict
    rng = np.random.default_rng(0)
    v = rng.integers(0, 2, 200)
    one, pairs = boot(np.arange(200))(v), boot(np.repeat(np.arange(200), 2))(np.repeat(v, 2))
    assert np.allclose(one, pairs)  # a repeated question on the same passage adds no precision
    k = lambda x: [1] * x + [2] * (200 - x)
    base = {"right_nfc": k(150), "wrong_nfc": k(70), "truth": [1] * 200, "link": list(range(200))}
    assert verdict(summarise(base | {"right_nfd": k(110), "wrong_nfd": k(70)})) == "some content is read"
    assert verdict(summarise(base | {"right_nfd": k(70), "wrong_nfd": k(70)})) == "claim extends"
    assert verdict(summarise(base | {"right_nfc": k(70), "right_nfd": k(70), "wrong_nfd": k(70)})).startswith("says nothing")
