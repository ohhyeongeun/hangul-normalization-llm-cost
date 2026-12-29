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
