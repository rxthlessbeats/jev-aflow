"""AFlow's operators, with AFlow's prompts (in prompts.yaml) and return shapes, on our
LLM client.

Ported from scripts/operators.py, formatter.py and utils/sanitize.py in
https://github.com/FoundationAgents/AFlow. Two deliberate differences: generated
code runs in a subprocess instead of in-process exec, and two bugs the AFlow
README warns about are fixed (Programmer reading the wrong key, Test always
using HumanEval's public tests).
"""

import ast
import math
import re
from functools import cache

from nooa.decisions.client import BooleanQuestion, ChoiceQuestion

from jev_aflow.data import load
from jev_aflow.models import LLM
from jev_aflow.prompts import PROMPTS
from jev_aflow.sandbox import run_python

OPERATORS = {
    "code": ("Custom", "CustomCodeGenerate", "ScEnsemble", "Test"),
    "math": ("Custom", "ScEnsemble", "Programmer"),
    "qa": ("Custom", "AnswerGenerate", "ScEnsemble"),
}


ARMS = {
    "a": (),
    "b": ("JevGate",),
    "c": ("JevSelect",),
    "d": ("JevGate", "JevSelect"),
    "e": ("JevGate", "JevSelect", "JevRoute"),
}


def available(question_type: str, arm: str) -> tuple[str, ...]:
    return OPERATORS[question_type] + ARMS[arm]


def describe(question_type: str, arm: str) -> str:
    """The numbered operator list that goes into the optimizer prompt."""
    text = ""
    for number, name in enumerate(available(question_type, arm), 1):
        operator = PROMPTS.operators[name]
        interface = operator.interface
        if (
            question_type == "qa" and name == "ScEnsemble"
        ):  # it is not given the question
            interface = PROMPTS.sc_ensemble_qa_interface
        text += PROMPTS.operator_line.format(
            number=number,
            name=name,
            description=operator.description,
            interface=interface,
        )
    return text


# Entry points AFlow runs no public tests for: they need helper functions or name two problems.
UNTESTED = {
    "humaneval": {
        "find_zero",
        "decode_cyclic",
        "decode_shift",
        "by_length",
        "add",
        "triangle_area",
        "correct_bracketing",
        "solve",
        "sum_squares",
        "starts_one_ends",
    },
    "mbpp": {
        "remove_odd",
        "replace_spaces",
        "snake_to_camel",
        "Split",
        "swap_List",
        "square_Sum",
        "sort_sublists",
        "unique_sublists",
    },
}
DISALLOWED_IMPORTS = [
    "os",
    "sys",
    "subprocess",
    "multiprocessing",
    "matplotlib",
    "seaborn",
    "plotly",
    "bokeh",
    "ggplot",
    "pylab",
    "tkinter",
    "PyQt5",
    "wx",
    "pyglet",
]


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except (SyntaxError, MemoryError, ValueError):
        return False


def sanitize(code: str, entrypoint: str | None = None) -> str:
    """Keep the longest parseable run of lines, then only imports and top-level definitions.

    With an entrypoint, definitions it cannot reach are dropped.
    """
    lines = code.split("\n")
    best, best_length = (0, 0), 0
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            length = sum(1 for line in lines[i : j + 1] if line.strip())
            if length > best_length and _parses("\n".join(lines[i : j + 1])):
                best, best_length = (i, j), length
    code = "\n".join(lines[best[0] : best[1] + 1])
    try:
        tree = ast.parse(code)
    except (SyntaxError, MemoryError, ValueError):
        return code

    imports, definitions = [], []
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            imports.append(ast.unparse(node))
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            definitions.append((node.name, node))
        elif isinstance(node, ast.Assign):
            definitions += [
                (t.id, node) for t in node.targets if isinstance(t, ast.Name)
            ]

    names = {name for name, _ in definitions}
    if entrypoint in names:
        uses = {
            name: {
                n.id
                for n in ast.walk(node)
                if isinstance(n, ast.Name) and n.id in names
            }
            for name, node in definitions
        }
        reachable, stack = set(), [entrypoint]
        while stack:
            name = stack.pop()
            if name not in reachable:
                reachable.add(name)
                stack += uses[name]
        definitions = [(name, node) for name, node in definitions if name in reachable]
    return "\n".join(imports + [ast.unparse(node) for _, node in definitions])


async def xml_fill(llm: LLM, prompt: str, fields: dict[str, str]) -> dict:
    """Ask for <field>...</field> answers and return those found."""
    example = "\n".join(
        f"<{name}>{description}</{name}>" for name, description in fields.items()
    )
    response = await llm(prompt + PROMPTS.xml_format.format(example=example))
    return {
        name: text.strip()
        for name, text in re.findall(r"<(\w+)>(.*?)</\1>", response, re.DOTALL)
    }


async def code_fill(llm: LLM, prompt: str, function_name: str | None = None) -> dict:
    """Ask for Python code and return {"response": sanitized code}, or {"error": ...}."""
    prompt += PROMPTS.code_format
    if function_name:
        prompt += PROMPTS.code_format_entry_point.format(function_name=function_name)
    response = await llm(prompt)
    blocks = re.findall(r"```python\s*([\s\S]*?)\s*```", response) or re.findall(
        r"```\s*([\s\S]*?)\s*```", response
    )
    code = sanitize("\n\n".join(blocks) or response, function_name)
    if not code.strip():
        return {
            "error": f"Could not extract valid Python code. Raw response: {response}"
        }
    return {"response": code}


class Operator:
    def __init__(self, llm: LLM):
        self.llm = llm


class Custom(Operator):
    async def __call__(self, input: str, instruction: str) -> dict:
        return {"response": await self.llm(instruction + input)}


class AnswerGenerate(Operator):
    async def __call__(self, input: str) -> dict:
        prompt = PROMPTS.answer_generate.format(input=input)
        return await xml_fill(self.llm, prompt, PROMPTS.answer_generate_fields)


class CustomCodeGenerate(Operator):
    async def __call__(self, problem: str, entry_point: str, instruction: str) -> dict:
        return await code_fill(self.llm, instruction + problem, entry_point)


class ScEnsemble(Operator):
    async def __call__(self, solutions: list[str], problem: str | None = None) -> dict:
        letters = {chr(65 + i): solution for i, solution in enumerate(solutions)}
        text = "".join(
            PROMPTS.sc_ensemble_solution.format(letter=letter, solution=solution)
            for letter, solution in letters.items()
        )
        if problem is None:  # how the QA datasets call it
            prompt = PROMPTS.sc_ensemble_qa.format(solutions=text)
        else:
            prompt = PROMPTS.sc_ensemble.format(question=problem, solutions=text)
        response = await xml_fill(self.llm, prompt, PROMPTS.sc_ensemble_fields)
        letter = response.get("solution_letter", "").strip().upper()
        return {"response": letters.get(letter)}


class Programmer(Operator):
    async def __call__(self, problem: str, analysis: str = "None") -> dict:
        code, output, feedback = None, None, ""
        for _ in range(3):
            prompt = PROMPTS.programmer.format(
                problem=problem, analysis=analysis, feedback=feedback
            )
            code = (await code_fill(self.llm, prompt, "solve")).get("response")
            if not code:
                return {"code": code, "output": "No code generated", "success": False}
            banned = [
                m
                for m in DISALLOWED_IMPORTS
                if f"import {m}" in code or f"from {m}" in code
            ]
            if banned:
                succeeded = False
                output = f"Prohibited import: {banned[0]} and graphing functionalities"
            else:
                succeeded, output = await run_python(
                    code + "\n\nprint(solve())\n", timeout=30
                )
            if succeeded:
                return {"code": code, "output": output, "success": succeeded}
            feedback = PROMPTS.programmer_feedback.format(code=code, output=output)
        return {"code": code, "output": output, "success": succeeded}


@cache
def public_tests(dataset: str) -> dict[str, list[str]]:
    """Public test asserts by entry point; the first row wins where a name repeats."""
    tests: dict[str, list[str]] = {}
    for row in load(dataset, "public_test"):
        tests.setdefault(row["entry_point"], row["test"])
    return tests


class Test(Operator):
    async def failures(self, solution: str, entry_point: str) -> list | dict:
        """Failed public test cases, or {"exec_fail_case": ...} if the code does not run."""
        if entry_point in UNTESTED[self.llm.dataset]:
            return []
        failed = []
        for case in public_tests(self.llm.dataset).get(entry_point, []):
            code = f"{solution}\n\n\ndef check(candidate):\n    {case}\n\ncheck({entry_point})\n"
            succeeded, error = await run_python(code)
            if succeeded:
                continue
            if not error.splitlines()[-1].startswith("AssertionError"):
                return {"exec_fail_case": error}
            failed.append({"test_fail_case": {"test_case": case, "traceback": error}})
        return failed

    async def __call__(
        self, problem: str, solution: str, entry_point: str, test_loop: int = 3
    ) -> dict:
        for _ in range(test_loop):
            result = await self.failures(solution, entry_point)
            if not result:
                return {"result": True, "solution": solution}
            if isinstance(result, dict):
                executed = PROMPTS.test_did_not_run.format(
                    error=result["exec_fail_case"]
                )
                failed = PROMPTS.test_did_not_run_cases
            else:
                executed, failed = PROMPTS.test_ran, result
            prompt = PROMPTS.test_reflection.format(
                problem=problem, solution=solution, exec_pass=executed, test_fail=failed
            )
            solution = (await code_fill(self.llm, prompt))["response"]
        result = await self.failures(solution, entry_point)
        return {"result": not result, "solution": solution}


def extract_number(text) -> float | None:
    matches = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?|\d+\.\d+", str(text))
    try:
        return float(matches[-1].replace(",", ""))
    except (IndexError, ValueError):
        return None


def answer_key(dataset: str, answer: str):
    if dataset == "gsm8k":
        number = extract_number(answer)
        if number is not None and math.isfinite(number):
            return number
    return answer.strip()


class JevGate(Operator):
    async def __call__(
        self,
        problem: str,
        solution: str,
        criteria: str = "Is the proposed answer reliable and complete enough to accept without further work?",
    ) -> dict:
        answer = await self.llm.decide(
            "accept",
            {"problem": problem, "solution": solution},
            BooleanQuestion(instructions=criteria),
        )
        p = answer.probability_true
        if not 0 <= p <= 1:
            raise ValueError("Invalid decision probability")
        accept = p >= 0.5
        self.llm.decisions.append(
            {"operator": "JevGate", "probability": p, "accept": accept}
        )
        return {"accept": accept}


class JevSelect(Operator):
    async def __call__(
        self,
        solutions: list[str],
        problem: str,
        criteria: str = "Which candidate best solves the problem? Check the reasoning and required answer format.",
    ) -> dict:
        if (
            not isinstance(solutions, list)
            or not solutions
            or not all(isinstance(s, str) for s in solutions)
        ):
            raise ValueError("Expected a nonempty list of candidate strings")
        keys = [answer_key(self.llm.dataset, s) for s in solutions]
        if len(set(keys)) == 1:
            self.llm.decisions.append(
                {"operator": "JevSelect", "skipped": True, "index": 0}
            )
            return {"response": solutions[0]}
        names = {f"c{i}": f"Choose candidate c{i}" for i in range(len(solutions))}
        answer = await self.llm.decide(
            "best",
            {
                "problem": problem,
                "candidates": dict(zip(names, solutions, strict=True)),
            },
            ChoiceQuestion(instructions=criteria, criteria=names),
        )
        if answer.selected not in names:
            raise ValueError("Jev returned an unknown candidate")
        index = list(names).index(answer.selected)
        self.llm.decisions.append({"operator": "JevSelect", "index": index})
        return {"response": solutions[index]}


class JevRoute(Operator):
    async def __call__(self, problem: str, options: dict[str, str]) -> dict:
        if (
            not isinstance(options, dict)
            or len(options) < 2
            or not all(
                isinstance(k, str) and k and isinstance(v, str) and v
                for k, v in options.items()
            )
        ):
            raise ValueError("Expected at least two named strategies with descriptions")
        answer = await self.llm.decide(
            "route",
            {"problem": problem},
            ChoiceQuestion(
                instructions="Choose the least expensive strategy likely to solve the problem correctly.",
                criteria=options,
            ),
        )
        if answer.selected not in options:
            raise ValueError("Jev returned an unknown route")
        self.llm.decisions.append({"operator": "JevRoute", "selected": answer.selected})
        return {"selected": answer.selected}
