"""Per-question checkpoints. Every aggregate is derived from these records."""

import asyncio
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from pydantic import BaseModel

from jev_aflow.models import LLM, Usage, combined


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def fingerprint(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def lock_settings(root: Path, settings: dict):
    path = root / "settings.json"
    if path.exists():
        previous = json.loads(path.read_text())
        changed = [
            k
            for k in settings.keys() | previous.keys()
            if previous.get(k) != settings.get(k)
        ]
        if changed:
            raise ValueError(
                f"{root}: incompatible {', '.join(changed)}. Use another --run."
            )
    else:
        write(path, settings)


class Step(BaseModel):
    output: Any
    seconds: float
    usage: dict[str, Usage]
    decisions: list[dict]
    error: str | None = None


async def measure(dataset, operation) -> Step:
    llm = LLM("executor", dataset)
    start = time.monotonic()
    value = await operation(llm)
    return Step(
        output=value,
        seconds=time.monotonic() - start,
        usage=llm.usage,
        decisions=llm.decisions,
    )


class Trial(BaseModel):
    score: float
    steps: list[Step]


def metrics(trials: list[Trial]) -> dict:
    steps = [step for trial in trials for step in trial.steps]
    counts = Counter(
        event["operator"]
        for step in steps
        for event in step.decisions
        if not event.get("skipped")
    )
    usage = {
        role: combined(s.usage[role] for s in steps if role in s.usage)
        for role in ("executor", "jev")
    }
    total = combined(usage.values())
    n = len(trials)
    return {
        "problems": n,
        "score": mean(t.score for t in trials),
        "usd_per_1000": 1000 * total.usd / n,
        "tokens_per_problem": (total.input_tokens + total.output_tokens) / n,
        "calls_per_problem": total.calls / n,
        "seconds_per_problem": sum(s.seconds for s in steps) / n,
        "jev_rate": sum(any("jev" in s.usage for s in t.steps) for t in trials) / n,
        "jev_calls": dict(counts),
        "errors": sum(any(s.error for s in t.steps) for t in trials),
        "total": total.model_dump(),
        "by_role": {role: value.model_dump() for role, value in usage.items()},
    }


async def collect(path, rows, repeats, concurrency, run):
    """Append completed examples immediately. A restart only schedules missing pairs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    if path.exists():
        with path.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
                record = json.loads(line)
                key = record["repeat"], record["index"]
                if key in records or not (
                    0 <= key[0] < repeats and 0 <= key[1] < len(rows)
                ):
                    raise ValueError(f"Inconsistent checkpoint {path}")
                records[key] = record
    pairs = iter(
        (rep, i)
        for rep in range(repeats)
        for i in range(len(rows))
        if (rep, i) not in records
    )
    total = len(rows) * repeats
    started = time.monotonic() - max(
        (r["elapsed_seconds"] for r in records.values()), default=0
    )

    async def worker(f):
        for rep, index in pairs:
            result = await run(rows[index], rep, index)
            record = dict(
                repeat=rep,
                index=index,
                elapsed_seconds=time.monotonic() - started,
                **result,
            )
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            records[rep, index] = record
            if len(records) % 25 == 0 or len(records) == total:
                print(
                    f"  {len(records)}/{total}  {time.monotonic() - started:.1f}s",
                    flush=True,
                )

    with path.open("a") as f:
        tasks = [asyncio.create_task(worker(f)) for _ in range(min(concurrency, total))]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return [records[key] for key in sorted(records)]
