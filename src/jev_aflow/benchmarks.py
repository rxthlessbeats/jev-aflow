"""Benchmark scoring and the starting workflow for each dataset, ported from AFlow's
benchmarks/*.py and workspace/*/workflows/round_1/graph.py."""

import inspect
import re
import string
from collections import Counter
from collections.abc import Awaitable, Callable
from math import isclose
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from jev_aflow.operators import extract_number, run_python, sanitize
from jev_aflow.prompts import PROMPTS

CODE_TEMPLATE = '''class Workflow:
    def __init__(
        self,
        name: str,
        llm_config,
        dataset: DatasetType,
    ) -> None:
        self.name = name
        self.dataset = dataset
        self.llm = create_llm_instance(llm_config)
        self.custom = operator.Custom(self.llm)
        self.custom_code_generate = operator.CustomCodeGenerate(self.llm)

    async def __call__(self, problem: str, entry_point: str):
        """
        Implementation of the workflow
        Custom operator to generate anything you want.
        But when you want to get standard code, you should use custom_code_generate operator.
        """
        # await self.custom(input=, instruction="")
        solution = await self.custom_code_generate(problem=problem, entry_point=entry_point, instruction="") # But When you want to get standard code ,you should use customcodegenerator.
        return solution['response'], self.llm.get_usage_summary()["total_cost"]
'''

TEXT_TEMPLATE = '''class Workflow:
    def __init__(
        self,
        name: str,
        llm_config,
        dataset: DatasetType,
    ) -> None:
        self.name = name
        self.dataset = dataset
        self.llm = create_llm_instance(llm_config)
        self.custom = operator.Custom(self.llm)

    async def __call__(self, problem: str):
        """
        Implementation of the workflow
        """
        solution = await self.custom(input=problem, instruction="")
        return solution['response'], self.llm.get_usage_summary()["total_cost"]
'''

# Helpers three HumanEval problems assume exist next to the solution.
HUMANEVAL_HELPERS = {
    "decode_cyclic": 'def encode_cyclic(s: str):\n    groups = [s[(3 * i):min((3 * i + 3), len(s))] for i in range((len(s) + 2) // 3)]\n    groups = [(group[1:] + group[0]) if len(group) == 3 else group for group in groups]\n    return "".join(groups)\n\n\n',
    "decode_shift": 'def encode_shift(s: str):\n    return "".join([chr(((ord(ch) + 5 - ord("a")) % 26) + ord("a")) for ch in s])\n\n\n',
    "find_zero": "def poly(xs: list, x: float):\n    return sum(coeff * (x ** i) for i, coeff in enumerate(xs))\n\n\n",
}
CODE_PRELUDE = (
    "import math, hashlib, re\nfrom typing import List, Dict, Tuple, Optional, Any\n\n"
)
# Compares two answers the way AFlow's MATH scorer does. Run through run_python because
# sympy evaluates the strings it parses and can take arbitrarily long on them.
SYMBOLIC_EQUAL = """
from math import isclose
from sympy import N, simplify
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import parse_expr


def parse(text):
    for parser in (parse_expr, parse_latex):
        try:
            return parser(text)
        except Exception:
            pass
    return text


def equal(a, b):
    try:
        if simplify(a - b) == 0:
            return True
    except Exception:
        pass
    try:
        return isclose(N(a), N(b), abs_tol=1e-3)
    except Exception:
        return False


print("equal" if equal(parse({a!r}), parse({b!r})) else "different")
"""


class Mismatch(BaseModel):
    """A failed problem as AFlow logs it. The optimizer is shown three of these per edit."""

    question: str
    right_answer: Any
    model_output: Any
    extracted_output: Any
    extract_answer_code: str = "None"


Scored = tuple[float, float, Mismatch | None]  # score, cost, log entry


# Each scorer takes a data row and `run`, which calls the workflow, and returns
# (score, cost, log entry or None).


async def failed_test(
    prediction: str, entry_point: str, test: str, call: str, helpers: str = ""
) -> str | None:
    """Run a solution against a benchmark's test: None if it passes, else what went wrong."""
    solution = sanitize(prediction, entry_point)
    passed, error = await run_python(
        f"{CODE_PRELUDE}{helpers}{solution}\n\n{test}\n\n{call}\n"
    )
    if passed:
        return None
    if error == "Execution timed out":
        return "Execution timed out. Please check if your solution contains infinite loops or overly time-consuming operations."
    reason = (error.splitlines() or [""])[-1]
    return f"Error: {reason}.\n Solution: {solution}.\n Test: {test}"


def failed_code(row: dict, right_answer: str, prediction) -> Mismatch:
    return Mismatch(
        question=row["prompt"],
        right_answer=right_answer,
        model_output=prediction,
        extracted_output=0.0,
    )


async def score_humaneval(row: dict, run) -> Scored:
    entry_point = row["entry_point"]
    prediction, cost = await run(row["prompt"], entry_point)
    failure = await failed_test(
        prediction,
        entry_point,
        row["test"],
        f"check({entry_point})",
        HUMANEVAL_HELPERS.get(entry_point, ""),
    )
    if failure is None:
        return 1.0, cost, None
    right_answer = f"{failure}\nCorrect Solution:\ndef {entry_point}(params you should put here):\n\n{row['canonical_solution']}"
    return 0.0, cost, failed_code(row, right_answer, prediction)


async def score_mbpp(row: dict, run) -> Scored:
    prediction, cost = await run(row["prompt"], row["entry_point"])
    failure = await failed_test(prediction, row["entry_point"], row["test"], "check()")
    if failure is None:
        return 1.0, cost, None
    right_answer = f"{failure}\nCorrect Solution:{row['code']}"
    return 0.0, cost, failed_code(row, right_answer, prediction)


async def score_gsm8k(row: dict, run) -> Scored:
    expected = extract_number(row["answer"])
    output, cost = await run(row["question"])
    predicted = extract_number(output)
    if predicted is not None and abs(expected - predicted) <= 1e-6:
        return 1.0, cost, None
    log = Mismatch(
        question=row["question"],
        right_answer=expected,
        model_output=output,
        extracted_output=predicted,
    )
    return 0.0, cost, log


def extract_model_answer(text: str) -> str:
    # The optimizer is shown this function's source next to failed MATH problems.
    pattern = r"\\boxed{((?:[^{}]|{[^{}]*})*)}"
    boxed_matches = re.findall(pattern, text, re.DOTALL)
    if boxed_matches:
        return boxed_matches[-1].strip()

    sentence_end_pattern = r"(?<!\d)[.!?]\s+"
    sentences = re.split(sentence_end_pattern, text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences[-1] if sentences else ""


def parse_digits(text: str) -> float | None:
    """A number, allowing thousands separators and a trailing percent sign."""
    text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        pass
    if text.endswith("%"):
        try:
            return float(text[:-1].removesuffix("\\")) / 100
        except ValueError:
            pass
    return None


async def math_equal(prediction: str, reference: str) -> bool:
    if prediction == reference:
        return True
    numbers = parse_digits(prediction), parse_digits(reference)
    if None not in numbers:
        return isclose(*numbers, abs_tol=1e-3)
    succeeded, out = await run_python(SYMBOLIC_EQUAL.format(a=prediction, b=reference))
    return succeeded and out.endswith("equal")


async def score_math(row: dict, run) -> Scored:
    output, cost = await run(row["problem"])
    predicted = extract_model_answer(output)
    if await math_equal(predicted, extract_model_answer(row["solution"])):
        return 1.0, cost, None
    log = Mismatch(
        question=row["problem"],
        right_answer=row["solution"],
        model_output=output,
        extracted_output=predicted,
        extract_answer_code=inspect.getsource(extract_model_answer),
    )
    return 0.0, cost, log


def f1(ground_truth: str, prediction: str) -> float:
    """Token-overlap F1 after lowercasing and dropping punctuation and articles."""

    def tokens(text: str) -> list[str]:
        text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
        return re.sub(r"\b(a|an|the)\b", " ", text).split()

    predicted, truth = tokens(prediction), tokens(ground_truth)
    same = sum((Counter(predicted) & Counter(truth)).values())
    if not same:
        return 0.0
    precision, recall = same / len(predicted), same / len(truth)
    return 2 * precision * recall / (precision + recall)


def low_f1(question: str, answer: str, output: str, score: float) -> Mismatch | None:
    """AFlow logs an F1 below 0.3 as a failure."""
    if score >= 0.3:
        return None
    return Mismatch(
        question=question,
        right_answer=answer,
        model_output=output,
        extracted_output=output,
    )


async def score_hotpotqa(row: dict, run) -> Scored:
    paragraphs = [item[1] for item in row["context"] if isinstance(item[1], list)]
    context = "\n".join(" ".join(paragraph) for paragraph in paragraphs)
    question, answer = row["question"], row["answer"]
    output, cost = await run(
        PROMPTS.hotpotqa_input.format(context=context, question=question)
    )
    score = f1(answer, output)
    return score, cost, low_f1(question, answer, output, score)


async def score_drop(row: dict, run) -> Scored:
    """Best F1 between any reference answer and any "|"-separated part of the output."""
    output, cost = await run(row["context"])
    score = max(
        f1(answer, part)
        for answer in row["ref_text"].split("|")
        if answer.strip()
        for part in output.split("|")
    )
    return score, cost, low_f1(row["context"], row["ref_text"], output, score)


class Benchmark(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Names the task for the optimizer and picks the operators it is offered.
    question_type: Literal["code", "math", "qa"]
    template: str  # the starting workflow
    score: Callable[..., Awaitable[Scored]]
    # Seconds one problem may take. AFlow limits only HumanEval; the default is not
    # AFlow's, it keeps one stuck call from stalling a whole search.
    timeout: float = Field(600, gt=0)


BENCHMARKS = {
    "humaneval": Benchmark(
        question_type="code", template=CODE_TEMPLATE, score=score_humaneval, timeout=60
    ),
    "mbpp": Benchmark(question_type="code", template=CODE_TEMPLATE, score=score_mbpp),
    "gsm8k": Benchmark(question_type="math", template=TEXT_TEMPLATE, score=score_gsm8k),
    "math": Benchmark(question_type="math", template=TEXT_TEMPLATE, score=score_math),
    "hotpotqa": Benchmark(
        question_type="qa", template=TEXT_TEMPLATE, score=score_hotpotqa
    ),
    "drop": Benchmark(question_type="qa", template=TEXT_TEMPLATE, score=score_drop),
}
