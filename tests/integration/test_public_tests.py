import asyncio

import pytest

from jev_aflow.models import LLM
from jev_aflow.operators import (
    Test as PublicTest,  # pytest would collect a class named Test
)

GOOD = "def has_close_elements(numbers, threshold):\n    return any(abs(a - b) < threshold for i, a in enumerate(numbers) for b in numbers[i + 1:])"


@pytest.fixture
def humaneval():
    return PublicTest(LLM("executor", "humaneval"))


def test_correct_solution_has_no_failures(humaneval):
    assert asyncio.run(humaneval.failures(GOOD, "has_close_elements")) == []


def test_wrong_solution_lists_failed_cases(humaneval):
    wrong = GOOD.replace("<", ">")
    failed = asyncio.run(humaneval.failures(wrong, "has_close_elements"))
    assert isinstance(failed, list) and "test_fail_case" in failed[0]


def test_code_that_does_not_run_is_reported_as_such(humaneval):
    broken = "def has_close_elements(:"
    failed = asyncio.run(humaneval.failures(broken, "has_close_elements"))
    assert "SyntaxError" in failed["exec_fail_case"]


def test_mbpp_uses_its_own_public_tests():
    mbpp = PublicTest(LLM("executor", "mbpp"))
    right = "def tuple_to_int(nums):\n    return int(''.join(map(str, nums)))"
    assert asyncio.run(mbpp.failures(right, "tuple_to_int")) == []
    assert asyncio.run(mbpp.failures(right.replace("int(''", "str(''"), "tuple_to_int"))
