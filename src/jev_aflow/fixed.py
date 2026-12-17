"""Paired fixed workflows. Each method reuses exactly the same candidate outputs."""

import random
from collections import Counter, defaultdict

from jev_aflow import operators as op
from jev_aflow.benchmarks import BENCHMARKS
from jev_aflow.models import combined
from jev_aflow.records import Step, Trial, collect, measure, metrics, write

DIRECT = {
    "gsm8k": "Solve concisely. End with only the final number, without units.\n",
    "math": "Solve and put the final answer in \\boxed{}.\n",
    "qa": "Return only the shortest answer supported by the text.\n",
    "code": "Write a correct implementation of the requested function.\n",
}
EXTRA = "Check the constraints and edge cases independently before answering. "


async def paired(dataset: str, row: dict, seed: int, repeat: int, index: int):
    benchmark = BENCHMARKS[dataset]
    kind = benchmark.question_type
    steps, scores = {}, {}
    paths = {}
    prompt = DIRECT.get(dataset, DIRECT.get(kind))

    async def generate(llm, problem, entry_point, name):
        if name == "alternative":
            if kind == "math":
                result = await op.Programmer(llm)(problem)
                return result["output"] if result["success"] else ""
            if kind == "qa":
                return (await op.AnswerGenerate(llm)(problem)).get("answer", "")
            instruction = (
                "Use a different algorithm and check it against the examples.\n"
            )
        else:
            instruction = (EXTRA if name == "third" else "") + prompt
        if kind == "code":
            result = await op.CustomCodeGenerate(llm)(problem, entry_point, instruction)
            return result.get("response", "")
        return (await op.Custom(llm)(problem, instruction))["response"]

    # Scorers supply exactly the same public inputs as in search. Only the scorer reads gold.
    for name in ("direct", "alternative", "third"):

        async def solve(problem, entry_point=None, *, name=name):
            nonlocal question
            question = problem
            step = await measure(
                dataset, lambda llm: generate(llm, problem, entry_point, name)
            )
            if not step.output.strip():
                step.error = "Empty or invalid candidate"
            steps[name] = step
            return step.output, 0

        question = ""
        scores[name], _, _ = await benchmark.score(row, solve)
        paths[name] = [name]

    direct = steps["direct"].output
    valid = bool(direct.strip())
    if dataset == "gsm8k":
        valid = isinstance(op.answer_key(dataset, direct), float)
    elif dataset == "math":
        valid = "\\boxed{" in direct
    elif kind == "code":
        valid = f"def {row['entry_point']}(" in direct
    paths["rule_gate"] = ["direct"] if valid else ["direct", "alternative"]

    steps["gate"] = await measure(
        dataset, lambda llm: op.JevGate(llm)(question, direct)
    )
    accept = steps["gate"].output["accept"]
    paths["jev_gate"] = ["direct", "gate"] + ([] if accept else ["alternative"])
    scores["gate"] = scores["direct"]

    alternatives = {
        "math": "Generate and run Python to compute the answer.",
        "qa": "Work through the evidence before answering.",
        "code": "Use a second algorithm and check against examples.",
    }
    options = {
        "direct": "Use the fast direct solver.",
        "alternative": alternatives[kind],
    }
    steps["route"] = await measure(
        dataset, lambda llm: op.JevRoute(llm)(question, options)
    )
    paths["jev_route"] = ["route", steps["route"].output["selected"]]

    order = ["direct", "alternative", "third"]
    random.Random(f"{seed}/{repeat}/{index}").shuffle(order)
    answers = [steps[n].output for n in order]
    keys = [op.answer_key(dataset, s) for s in answers]
    vote = Counter(keys).most_common(1)[0][0]
    paths["majority"] = order
    paths["sc_ensemble"] = order + ["sc"]
    steps["sc"] = await measure(
        dataset,
        lambda llm: op.ScEnsemble(llm)(answers, question),
    )
    steps["select"] = await measure(
        dataset, lambda llm: op.JevSelect(llm)(answers, question)
    )
    for method in ("sc", "select"):
        answer = steps[method].output.get("response")
        if answer in answers:
            scores[method] = scores[order[answers.index(answer)]]
        else:
            steps[method].error = "Invalid selector response"
            scores[method] = 0.0
    paths["sc_skip_agreement"] = order if len(set(keys)) == 1 else paths["sc_ensemble"]
    paths["jev_select"] = order + ["select"]
    paths["gate_select"] = ["direct", "gate"] + (
        [] if accept else ["alternative", "third", "select"]
    )
    outcomes = {method: scores[path[-1]] for method, path in paths.items()}
    outcomes["majority"] = scores[order[keys.index(vote)]]
    return {
        "steps": {k: s.model_dump() for k, s in steps.items()},
        "paths": paths,
        "scores": outcomes,
        "agreement": len(set(keys)) == 1,
    }


def summarize(records):
    trials = defaultdict(list)
    actual = []
    fixes = harms = accepts = disagreements = correct = 0
    gate_correct = 0
    for record in records:
        steps = {k: Step.model_validate(s) for k, s in record["steps"].items()}
        scores = record["scores"]
        actual.extend(u for step in steps.values() for u in step.usage.values())
        for method, path in record["paths"].items():
            trials[method].append(
                Trial(score=scores[method], steps=[steps[k] for k in path])
            )
        accepts += int(steps["gate"].output["accept"])
        gate_correct += int(steps["gate"].output["accept"] == (scores["direct"] == 1))
        fixes += scores["jev_gate"] > scores["direct"]
        harms += scores["jev_gate"] < scores["direct"]
        if not record["agreement"]:
            disagreements += 1
            correct += scores["jev_select"]
    return {
        "actual": combined(actual).model_dump(),
        "methods": {k: metrics(v) for k, v in trials.items()},
        "gate_accept_rate": accepts / len(records),
        "gate_agreement_with_full_credit": gate_correct / len(records),
        "gate_improvements": fixes,
        "gate_regressions": harms,
        "disagreements": disagreements,
        "disagreement_rate": disagreements / len(records),
        "select_score_on_disagreements": correct / disagreements
        if disagreements
        else None,
    }


async def fixed(root, dataset, rows, seed, repeats, concurrency):
    async def run(row, rep, index):
        return await paired(dataset, row, seed, rep, index)

    records = await collect(root / "cases.jsonl", rows, repeats, concurrency, run)
    summary = summarize(records)
    write(root / "summary.json", summary)
    return summary
