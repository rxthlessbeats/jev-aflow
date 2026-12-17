"""Score the generated Python with the same operator restrictions on both splits."""

import asyncio
import time
from statistics import mean

from jev_aflow import operators, sandbox
from jev_aflow.benchmarks import BENCHMARKS
from jev_aflow.models import LLM, ProviderError
from jev_aflow.records import Step, Trial, collect, metrics, write


async def evaluate(
    directory, graph_dir, dataset, arm, rows, repeats, concurrency, *, validation
):
    benchmark = BENCHMARKS[dataset]
    names = operators.available(benchmark.question_type, arm)
    graph = (graph_dir / "graph.py").read_text()
    prompts = (graph_dir / "prompt.py").read_text()

    async def run(row, rep, index):
        llm = LLM("executor", dataset)
        allowed = {name: getattr(operators, name)(llm) for name in names}

        def cost():
            return sum(v.usd for v in llm.usage.values())

        output = ""

        async def call(*args):
            nonlocal output
            output = await sandbox.workflow(
                graph, prompts, dataset, args, allowed, cost
            )
            return output, cost()

        started = time.monotonic()
        error = None
        try:
            async with asyncio.timeout(benchmark.timeout):
                score, _, log = await benchmark.score(row, call)
        except ProviderError:
            raise
        except (
            sandbox.WorkflowError,
            KeyError,
            ValueError,
            TypeError,
            IndexError,
            TimeoutError,
        ) as exc:
            score, log = 0.0, None
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
        step = Step(
            output=output,
            seconds=time.monotonic() - started,
            usage=llm.usage,
            decisions=llm.decisions,
            error=error,
        )
        return {
            "score": score,
            "step": step.model_dump(),
            "failure": log.model_dump() if log and validation else None,
        }

    records = await collect(directory / "cases.jsonl", rows, repeats, concurrency, run)
    samples = [
        Trial(score=r["score"], steps=[Step.model_validate(r["step"])]) for r in records
    ]
    result = metrics(samples)
    result["elapsed_seconds"] = max(r["elapsed_seconds"] for r in records)
    result["scores"] = [
        mean(t.score for t in samples[i :: len(rows)]) for i in range(len(rows))
    ]
    if validation:
        write(directory / "log.json", [r["failure"] for r in records if r["failure"]])
    write(directory / "metrics.json", result)
    return result
