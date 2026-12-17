"""AFlow Python rewrites. Arms differ only in the available workflow operators."""

import json
import math
import random
import re
import statistics
import time

from pydantic import BaseModel

from jev_aflow import operators
from jev_aflow.benchmarks import BENCHMARKS
from jev_aflow.evaluation import evaluate
from jev_aflow.models import LLM, Usage, combined
from jev_aflow.prompts import PROMPTS
from jev_aflow.records import fingerprint, write

TOP = 3


class RoundResult(BaseModel):
    round: int
    score: float
    avg_cost: float
    scores: list[float]


def selection_probabilities(scores: list[float], alpha: float = 0.2, lam: float = 0.3):
    """AFlow's parent distribution: a softmax over scores in percent, mixed with uniform."""
    weights = [math.exp(alpha * 100 * (score - max(scores))) for score in scores]
    return [lam / len(scores) + (1 - lam) * weight / sum(weights) for weight in weights]


def round_means(scores: list[tuple[int, float]]) -> dict[int, float]:
    """Mean by round, in round order, from (round, value) of every validation run."""
    by_round: dict[int, list[float]] = {}
    for round_number, score in scores:
        by_round.setdefault(round_number, []).append(score)
    return {r: sum(by_round[r]) / len(by_round[r]) for r in sorted(by_round)}


def candidates(scores: list[tuple[int, float]], sample: int) -> list[tuple[int, float]]:
    """From (round, score) of every validation run: the `sample` best rounds by mean
    score, plus round 1 (the template), each as (round, mean score), best first.

    The AFlow paper always keeps the template in the pool; its public code only keeps it
    when it ranks in the top `sample`. This follows the paper.
    """
    means = sorted(round_means(scores).items(), key=lambda mean: mean[1], reverse=True)
    top = means[:sample]
    if all(round_number != 1 for round_number, _ in top):
        top.append(next(mean for mean in means if mean[0] == 1))
    return top


def round_costs(results: list[RoundResult]) -> dict[int, float]:
    """Mean cost per problem by round, in USD."""
    return round_means([(r.round, r.avg_cost) for r in results])


def utilities(
    means: dict[int, float], costs: dict[int, float], kappa: float
) -> dict[int, float]:
    """What parents are ranked and sampled by: the mean score, less `kappa` accuracy
    points for each doubling of the cost per problem over the cheapest round's.

    With kappa 0 this is the score, which is AFlow's selection. A round that cost
    nothing, because every problem failed, counts as the cheapest that cost something.
    """
    paid = [cost for cost in costs.values() if cost > 0]
    if not kappa or not paid:
        return means
    cheapest = min(paid)
    return {
        r: score - kappa / 100 * math.log2(max(costs[r], cheapest) / cheapest)
        for r, score in means.items()
    }


def chosen(results: list[RoundResult]) -> int:
    """The round a search keeps: the cheapest per problem among those within one
    standard error of the best mean score. The rounds score the same problems, so the
    standard error is that of the mean gap to the best round over the problems, each
    problem's score averaged over the validation runs."""
    means = round_means([(r.round, r.score) for r in results])
    costs = round_costs(results)
    problems = {
        number: [
            statistics.mean(scores)
            for scores in zip(*(r.scores for r in results if r.round == number))
        ]
        for number in means
    }
    best = max(means, key=means.get)

    def close(number: int) -> bool:
        gaps = [b - s for b, s in zip(problems[best], problems[number], strict=True)]
        error = statistics.stdev(gaps) / math.sqrt(len(gaps)) if len(gaps) > 1 else 0.0
        # A round behind on a single problem is exactly one standard error behind.
        return statistics.mean(gaps) <= error + 1e-12

    return min(filter(close, means), key=lambda r: (costs[r], -means[r]))


def converged(means: list[float], patience: int) -> bool:
    """AFlow's early stop: the mean of the TOP best round scores is the same after each
    of the last `patience` rounds as before them. `means` is in round order."""
    tops = [
        sum(sorted(means[: count + 1], reverse=True)[:TOP])
        for count in range(TOP - 1, len(means))
    ]
    return 0 < patience < len(tops) and len(set(tops[-patience - 1 :])) == 1


def unfence(text):
    match = re.fullmatch(r"\s*```(?:python)?\s*\n(.*)\n```\s*", text, re.DOTALL)
    return match[1] if match else text


def make_graph(directory, graph, prompt):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "graph.py").write_text(graph)
    (directory / "prompt.py").write_text(prompt)
    return fingerprint([graph, prompt])


def check_graph(directory, expected):
    graph = (directory / "graph.py").read_text()
    prompts = (directory / "prompt.py").read_text()
    if fingerprint([graph, prompts]) != expected:
        raise ValueError(f"Changed workflow at {directory}. Use another --run.")


async def expand(directory, parent, source, prior, failures, dataset, arm):
    kind = BENCHMARKS[dataset].question_type
    experience = PROMPTS.experience_none.format(round=parent.round)
    if prior:
        experience = PROMPTS.experience_header.format(score=parent.score)
        for m, improved in prior.items():
            template = (
                PROMPTS.experience_succeeded if improved else PROMPTS.experience_failed
            )
            experience += template.format(modification=m)
        experience += PROMPTS.experience_note
    prompt = (
        PROMPTS.optimizer_input.format(
            experience=experience,
            score=parent.score,
            graph=(source / "graph.py").read_text(),
            prompt=(source / "prompt.py").read_text(),
            operator_description=operators.describe(kind, arm),
            log="\n\n".join(json.dumps(entry, indent=4) for entry in failures),
        )
        + PROMPTS.optimizer_custom_use
        + PROMPTS.optimizer_task.format(type=kind)
    )
    started = time.monotonic()
    llm = LLM("optimizer")
    record = {"parent": parent.round, "error": "No new valid edit in five attempts"}
    for _ in range(5):
        reply = await operators.xml_fill(llm, prompt, PROMPTS.optimizer_fields)
        change = reply.get("modification", "")
        if not reply.get("graph") or not change or change in prior:
            continue
        graph = unfence(reply["graph"])
        prompts = unfence(reply.get("prompt", ""))
        try:
            compile(graph, "graph.py", "exec")
            compile(prompts, "prompt.py", "exec")
        except (SyntaxError, ValueError):
            continue
        record = {
            "parent": parent.round,
            "modification": change,
            "workflow": make_graph(directory, graph, prompts),
        }
        break
    record["optimizer_seconds"] = time.monotonic() - started
    record["optimizer"] = combined(llm.usage.values()).model_dump()
    write(directory / "edit.json", record)
    return record


async def search(
    root, dataset, arm, rows, seed, rounds, repeats, concurrency, kappa, patience
):
    """Reconstruct state from completed rounds so resuming replays the RNG."""
    folder = root / arm
    if (folder / "test").exists():
        raise ValueError(
            "Selection is frozen after held-out evaluation. Use another --run."
        )
    if any(int(p.name.split("_")[1]) > rounds + 1 for p in folder.glob("round_*")):
        raise ValueError(
            "Cannot shorten a previous search. Increase --rounds or change --run."
        )
    (folder / "complete.json").unlink(missing_ok=True)
    rng = random.Random(seed)
    results, history, locations = [], [], {}
    total = Usage()
    optimizer = Usage()
    elapsed = 0
    for number in range(1, rounds + 2):
        if number == 1:
            directory = root / "template"
            graph = BENCHMARKS[dataset].template
            prompts = PROMPTS.starting_prompt_file
            edit = {
                "parent": None,
                "modification": "template",
                "optimizer": Usage().model_dump(),
                "workflow": fingerprint([graph, prompts]),
            }
            if not (directory / "graph.py").exists():
                make_graph(directory, graph, prompts)
        else:
            means = {r.round: r.score for r in results}
            if converged(list(means.values()), patience):
                break
            ranked = utilities(means, round_costs(results), kappa)
            pool = candidates(list(ranked.items()), TOP)
            picked = rng.choices(pool, selection_probabilities([v for _, v in pool]))[
                0
            ][0]
            parent = next(r for r in results if r.round == picked)
            source = locations[picked]
            log = json.loads((source / "log.json").read_text())
            failures = rng.sample(log, min(3, len(log)))
            directory = folder / f"round_{number}"
            if (directory / "edit.json").exists():
                edit = json.loads((directory / "edit.json").read_text())
                if edit["parent"] != picked:
                    raise ValueError("Parent choice changed. Use another --run.")
            else:
                prior = {
                    h["modification"]: h.get("score", -1) > parent.score
                    for h in history
                    if h["parent"] == picked and h.get("modification")
                }
                edit = await expand(
                    directory, parent, source, prior, failures, dataset, arm
                )
        print(
            f"{arm.upper()} round {number}  {edit.get('modification', edit.get('error'))}",
            flush=True,
        )
        paid = Usage.model_validate(edit["optimizer"])
        optimizer = combined([optimizer, paid])
        total = combined([total, paid])
        item = {"round": number, **edit}
        if "workflow" in edit:
            check_graph(directory, edit["workflow"])
            if (directory / "metrics.json").exists():
                stats = json.loads((directory / "metrics.json").read_text())
            else:
                stats = await evaluate(
                    directory,
                    directory,
                    dataset,
                    arm,
                    rows,
                    repeats,
                    concurrency,
                    validation=True,
                )
            scores = stats.pop("scores")
            total = combined([total, Usage.model_validate(stats["total"])])
            item.update(stats)
            if stats["errors"] == stats["problems"]:
                item["error"] = "Every problem raised a workflow error"
                if number == 1:
                    raise ValueError(
                        f"Starting workflow failed. Check {directory}/cases.jsonl"
                    )
            else:
                results.append(
                    RoundResult(
                        round=number,
                        score=stats["score"],
                        avg_cost=stats["usd_per_1000"] / 1000,
                        scores=scores,
                    )
                )
                locations[number] = directory
            print(
                f"  score {stats['score']:.4f}  USD {stats['usd_per_1000']:.4f}/1k  errors {stats['errors']}",
                flush=True,
            )
        elapsed += item.get("optimizer_seconds", 0) + item.get("elapsed_seconds", 0)
        item["cumulative_seconds"] = elapsed
        item["cumulative"] = total.model_dump()
        history.append(item)
        winner = chosen(results)
        summary = {
            "arm": arm,
            "selected_round": winner,
            "selected": history[winner - 1],
            "peak_score": max(r.score for r in results),
            "total": total.model_dump(),
            "optimizer": optimizer.model_dump(),
            "rounds": history,
        }
        write(folder / "summary.json", summary)
    write(
        folder / "complete.json",
        {"selected_round": winner, "workflow": summary["selected"]["workflow"]},
    )
    return summary


async def held_out(root, dataset, arm, rows, repeats, concurrency):
    folder = root / arm
    frozen = json.loads((folder / "complete.json").read_text())
    winner = frozen["selected_round"]
    source = root / "template" if winner == 1 else folder / f"round_{winner}"
    check_graph(source, frozen["workflow"])
    directory = folder / "test"
    return await evaluate(
        directory, source, dataset, arm, rows, repeats, concurrency, validation=False
    )
