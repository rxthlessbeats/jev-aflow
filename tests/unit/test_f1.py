import pytest

from jev_aflow.benchmarks import f1


def test_ignores_case_punctuation_and_articles():
    assert f1("The Eiffel Tower", "eiffel tower!") == 1.0


def test_no_overlap_scores_zero():
    assert f1("Paris", "London") == 0.0
    assert f1("Paris", "") == 0.0


def test_partial_overlap():
    assert f1("Barack Obama", "Obama") == pytest.approx(2 / 3)
