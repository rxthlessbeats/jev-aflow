import asyncio

from jev_aflow.benchmarks import math_equal, score_math


def test_equal_strings_and_numbers():
    assert asyncio.run(math_equal(r"\frac{1}{2}", r"\frac{1}{2}"))
    assert asyncio.run(math_equal("1,000", "1000"))
    assert not asyncio.run(math_equal("3", "4"))


def test_symbolically_equal_expressions():
    assert asyncio.run(math_equal("0.5", "1/2"))
    assert asyncio.run(math_equal("x**2 + 2*x + 1", "(x + 1)**2"))
    assert not asyncio.run(math_equal("x + 1", "x + 2"))


def test_text_that_is_not_math_is_not_equal():
    assert not asyncio.run(math_equal("The answer is seven", "7"))


def test_score_math_reads_the_boxed_answer(canned):
    row = {"problem": "1/2 as a decimal?", "solution": r"It is $\boxed{0.5}$."}
    assert asyncio.run(score_math(row, canned(r"So \boxed{1/2}")))[0] == 1.0
    score, _, log = asyncio.run(score_math(row, canned("It is 0.6")))
    assert score == 0.0 and log.extracted_output == "It is 0.6"
    assert "def extract_model_answer" in log.extract_answer_code
