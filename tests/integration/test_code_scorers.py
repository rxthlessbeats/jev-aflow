import asyncio

from jev_aflow.benchmarks import score_humaneval, score_mbpp

RIGHT = "def add_one(x):\n    return x + 1"
WRONG = "def add_one(x):\n    return x"
HUMANEVAL = {
    "prompt": "def add_one(x):\n",
    "entry_point": "add_one",
    "canonical_solution": "    return x + 1\n",
    "test": "def check(candidate):\n    assert candidate(1) == 2\n",
}
MBPP = {
    "prompt": "Add one.\n\ndef add_one(x):",
    "entry_point": "add_one",
    "code": RIGHT,
    "test": "def check():\n    assert add_one(1) == 2\n",
}


def test_humaneval_passes_a_correct_solution(canned):
    assert asyncio.run(score_humaneval(HUMANEVAL, canned(RIGHT)))[0] == 1.0


def test_humaneval_accepts_a_fenced_solution(canned):
    fenced = f"Here it is:\n```python\n{RIGHT}\n```"
    assert asyncio.run(score_humaneval(HUMANEVAL, canned(fenced)))[0] == 1.0


def test_humaneval_log_shows_the_error_solution_and_test(canned):
    score, cost, log = asyncio.run(score_humaneval(HUMANEVAL, canned(WRONG)))
    assert (score, cost) == (0.0, 0.5)
    assert "Error: AssertionError" in log.right_answer
    assert "Solution: def add_one(x)" in log.right_answer
    assert "Test: def check(candidate)" in log.right_answer
    assert log.right_answer.endswith("    return x + 1\n")


def test_mbpp_runs_its_argument_free_check(canned):
    assert asyncio.run(score_mbpp(MBPP, canned(RIGHT)))[0] == 1.0
    score, _, log = asyncio.run(score_mbpp(MBPP, canned(WRONG)))
    assert score == 0.0 and log.right_answer.endswith(f"Correct Solution:{RIGHT}")
