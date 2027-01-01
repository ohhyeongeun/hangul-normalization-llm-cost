"""Offline tests. No model weights or corpus fetches."""
from copy import deepcopy
import json
import pytest

from analyze import HERE, analyze, archived, index, table, validate
from run import BASE, match, mentioned, nfd, options, order, prompt


def test_positions():
    orders = [order(i, "ko_shuffle") for i in range(300)]
    assert len(set(orders)) == 24 and orders.count(BASE) == 14
    for i, p in enumerate(orders):
        assert sorted(p) == list(BASE)
        assert order(i, "ko_fixed") == BASE
        assert p == order(i, "text_shuffle_raw") == order(i, "en_shuffle")
        for gold in BASE:
            assert p[p.index(gold)] == gold


def test_prompt():
    row = dict(flores_passage="글", question="질문", mc_answer1="가", mc_answer2="나",
               mc_answer3="다", mc_answer4="라")
    assert options(row, "ABDC") == list("가나라다")
    assert prompt(row, 0, "ko_shuffle").endswith("A. 가\nB. 나\nC. 라\nD. 다\n정답:")
    s = prompt(row, 0, "text_shuffle")
    assert "A." not in s and "- 라\n- 다" in s and s.endswith("<|im_start|>assistant\n")


def test_generation_scores():
    opts = ["한글", "정답", "보기", "테스트"]
    assert match("  "+nfd("정답")+"\n", opts, 3) == ("B", "exact")
    assert match("정답", opts, 128) == ("-", "limit")
    assert match("정답", ["정답"]*4, 1) == ("-", "duplicate")
    assert match("정답입니다.", opts, 3) == ("-", "other")
    assert mentioned("정답입니다.", opts, 3) == "B"
    assert mentioned("정답 및 한글", opts, 5) == "-"
    assert mentioned("정답", opts, 128) == "-"


def test_archive():
    data = archived()
    assert analyze(data) == json.loads((HERE/"summary.json").read_text())
    assert table(data) == (HERE/"choices.csv").read_text()
    with pytest.raises(ValueError):
        index(list(data.values())[:-1])
    with pytest.raises(ValueError):
        index(list(data.values()) + [next(iter(data.values()))])
    bad = deepcopy(data["ko_shuffle",0])
    bad["hit"] = 1-bad["hit"]
    with pytest.raises(ValueError):
        validate(bad)
