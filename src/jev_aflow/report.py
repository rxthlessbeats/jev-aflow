"""Materialize comparable per-policy metrics and cost-to-target curves."""

import csv
import json
from statistics import mean


def flatten(result):
    values = {
        k: result.get(k)
        for k in (
            "score",
            "problems",
            "usd_per_1000",
            "tokens_per_problem",
            "calls_per_problem",
            "seconds_per_problem",
            "jev_rate",
            "errors",
        )
    }
    for name in ("JevGate", "JevSelect", "JevRoute"):
        values[name] = result.get("jev_calls", {}).get(name, 0)
    for role in ("executor", "jev"):
        for key, value in result.get("by_role", {}).get(role, {}).items():
            values[f"{role}_{key}"] = value
    return values


def save_csv(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def report(root):
    comparisons, curves = [], []
    for path in sorted(root.glob("seed_*/*/*/summary.json")):
        trial = path.parent
        phase, arm = trial.parent.name, trial.name
        seed = int(trial.parent.parent.name.removeprefix("seed_"))
        data = json.loads(path.read_text())
        if phase == "fixed":
            for method, result in data["methods"].items():
                comparisons.append(
                    dict(
                        seed=seed,
                        phase=phase,
                        split=arm,
                        method=method,
                        **flatten(result),
                    )
                )
            continue
        if phase != "search":
            continue
        shared = {
            "seed": seed,
            "phase": phase,
            "method": arm,
            "round": data["selected_round"],
        }
        comparisons.append(
            dict(
                **shared,
                split="validate",
                **flatten(data["selected"]),
                peak_score=data["peak_score"],
                search_usd=data["total"]["usd"],
                search_seconds=data["rounds"][-1]["cumulative_seconds"],
                search_tokens=data["total"]["input_tokens"]
                + data["total"]["output_tokens"],
                optimizer_usd=data["optimizer"]["usd"],
                search_missing_usage=data["total"]["missing_usage"],
            )
        )
        best = 0
        for item in data["rounds"]:
            if not item.get("error"):
                best = max(best, item["score"])
            cum = item["cumulative"]
            curves.append(
                dict(
                    seed=seed,
                    arm=arm,
                    round=item["round"],
                    parent=item["parent"],
                    selected=item["round"] == data["selected_round"],
                    best_so_far=best,
                    cumulative_usd=cum["usd"],
                    cumulative_seconds=item["cumulative_seconds"],
                    cumulative_tokens=cum["input_tokens"] + cum["output_tokens"],
                    optimizer_usd=item["optimizer"]["usd"],
                    error=item.get("error"),
                    **flatten(item),
                )
            )
        test = trial / "test" / "metrics.json"
        if test.exists():
            comparisons.append(
                dict(**shared, split="test", **flatten(json.loads(test.read_text())))
            )
    if not comparisons:
        raise ValueError(f"No completed results under {root}")
    save_csv(root / "comparison.csv", comparisons)
    if curves:
        save_csv(root / "rounds.csv", curves)
    print(
        f"\n{'Phase':8} {'Split':9} {'Method':19} {'Seeds':>5} {'Score':>7} {'USD/1k':>9} {'Tok/q':>8} {'Sec/q':>7} {'Jev %':>7} {'Errors':>6}"
    )
    keys = sorted({(r["phase"], r["split"], r["method"]) for r in comparisons})
    for phase, split, method in keys:
        group = [
            r
            for r in comparisons
            if (r["phase"], r["split"], r["method"]) == (phase, split, method)
        ]

        def avg(key, group=group):
            return mean(r[key] for r in group)

        print(
            f"{phase:8} {split:9} {method:19} {len(group):5} {avg('score'):7.2%} "
            f"{avg('usd_per_1000'):9.4f} {avg('tokens_per_problem'):8.1f} "
            f"{avg('seconds_per_problem'):7.2f} {avg('jev_rate'):7.1%} {sum(r['errors'] for r in group):6}"
        )
    if any(
        r.get("search_missing_usage")
        or any(v for k, v in r.items() if k.endswith("missing_usage"))
        for r in comparisons
    ):
        print("Some calls have missing token counts. Costs and tokens are incomplete.")
    print(root / "comparison.csv")
    return comparisons
