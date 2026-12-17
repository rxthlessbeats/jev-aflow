import argparse
import asyncio
import json
from pathlib import Path

from jev_aflow import aflow, sandbox
from jev_aflow.benchmarks import BENCHMARKS
from jev_aflow.data import load
from jev_aflow.fixed import fixed
from jev_aflow.models import client, config
from jev_aflow.operators import ARMS
from jev_aflow.prompts import PROMPTS
from jev_aflow.records import fingerprint, lock_settings
from jev_aflow.report import report


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    p = argparse.ArgumentParser(prog="jev-aflow", description="Jev operators for AFlow")
    commands = p.add_subparsers(dest="action", required=True)
    commands.add_parser(
        "check", help="validate data, local keys and isolation without provider calls"
    )
    for action, help_text in (
        ("fixed", "paired operator comparison on shared candidates"),
        ("search", "optimize workflows on validation data"),
        ("test", "evaluate frozen search winners on the held-out split"),
        ("report", "rebuild CSVs from the saved results"),
    ):
        cmd = commands.add_parser(action, help=help_text, description=help_text)
        cmd.add_argument("dataset", choices=sorted(BENCHMARKS))
        cmd.add_argument(
            "--run", type=Path, default=Path("runs/main"), help="experiment root"
        )
        if action == "report":
            continue
        cmd.add_argument("--seeds", nargs="+", type=int, default=[0])
        cmd.add_argument("--concurrency", type=positive, default=4)
        cmd.add_argument(
            "--repeats",
            type=positive,
            default={"fixed": 1, "search": 5, "test": 3}[action],
            help="passes per workflow over the split",
        )
        if action != "test":
            cmd.add_argument(
                "--limit",
                type=positive,
                help="first N validation rows for a separate smoke run",
            )
        if action == "fixed":
            cmd.add_argument(
                "--split", choices=["validate", "test"], default="validate"
            )
        else:
            cmd.add_argument(
                "--arms",
                nargs="+",
                choices=sorted(ARMS),
                default=list("abcd"),
                help="a baseline, b Gate, c Select, d both, e both + Route",
            )
        if action == "search":
            cmd.add_argument(
                "--rounds",
                type=positive,
                default=20,
                help="target edits per arm, excluding template",
            )
            cmd.add_argument(
                "--patience",
                type=int,
                default=5,
                help="early stop after stable top three, 0 disables",
            )
            cmd.add_argument(
                "--kappa",
                type=float,
                default=0,
                help="parent score penalty in points per cost doubling",
            )
    return p


def model_settings():
    fields = ("model_name", "temperature", "reasoning_effort", "price", "api_style")
    return {
        role: {k: config(role)[k] for k in fields if k in config(role)}
        for role in ("optimizer", "executor", "jev")
    }


async def check():
    await sandbox.check()
    print("Isolated Python OK")
    for name in BENCHMARKS:
        a, b = load(name, "validate"), load(name, "test")
        if not a or not b:
            raise ValueError(f"{name} has an empty split")
        print(f"{name:12} {len(a):4} validation   {len(b):4} test")
    for role in ("executor", "optimizer", "jev"):
        client(role)
        print(f"{role}: {config(role)['model_name']} configured")
    print("No inference requests sent.")


async def run(args):
    action = args.action
    if action == "check":
        return await check()
    dataset = args.dataset
    base = args.run / dataset
    if action == "report":
        return report(base)
    split = getattr(args, "split", "test" if action == "test" else "validate")
    limit = getattr(args, "limit", None)
    if split == "test" and limit:
        raise ValueError("Use --limit only with validation data.")
    if action == "search" and (args.patience < 0 or not 0 <= args.kappa < float("inf")):
        raise ValueError("Invalid patience or kappa")
    await sandbox.check()
    rows = load(dataset, split)[:limit]
    if not rows:
        raise ValueError("No input rows")
    arms = getattr(args, "arms", [])
    client("executor")
    if action == "search":
        client("optimizer")
    if action == "fixed" or any(ARMS[a] for a in arms):
        client("jev")
    common = {
        "dataset": dataset,
        "models": model_settings(),
        "prompts": fingerprint(PROMPTS.model_dump()),
    }
    settings = dict(
        **common,
        split=split,
        rows=len(rows),
        data=fingerprint(rows),
        repeats=args.repeats,
    )
    if action == "search":
        settings.update(kappa=args.kappa, patience=args.patience)
    if action == "test":
        previous = base / "search" / "settings.json"
        if not previous.exists():
            raise ValueError(f"Complete a search under {base} before test.")
        original = json.loads(previous.read_text())
        if any(original.get(k) != v for k, v in common.items()):
            raise ValueError("Model or prompt settings differ from the search.")
        for seed in args.seeds:
            for arm in arms:
                folder = base / f"seed_{seed}" / "search" / arm
                if not (folder / "complete.json").exists():
                    raise ValueError(f"Complete the search first at {folder}.")
    lock_settings(
        base / (Path("fixed") / split if action == "fixed" else action), settings
    )
    for seed in dict.fromkeys(args.seeds):
        root = base / f"seed_{seed}"
        print(
            f"{action} {dataset} / {split} / seed {seed} / {len(rows)} × {args.repeats}",
            flush=True,
        )
        if action == "fixed":
            result = await fixed(
                root / "fixed" / split,
                dataset,
                rows,
                seed,
                args.repeats,
                args.concurrency,
            )
            print(
                f"Paired run USD {result['actual']['usd']:.5f}, "
                f"{result['disagreements']} disagreements, "
                f"gate improved {result['gate_improvements']}, regressed {result['gate_regressions']}"
            )
            continue
        for arm in dict.fromkeys(arms):
            folder = root / "search" / arm
            if action == "search":
                summary = await aflow.search(
                    root / "search",
                    dataset,
                    arm,
                    rows,
                    seed,
                    args.rounds,
                    args.repeats,
                    args.concurrency,
                    args.kappa,
                    args.patience,
                )
                print(
                    f"{arm} selected round {summary['selected_round']}, "
                    f"standalone search USD {summary['total']['usd']:.5f}"
                )
            else:
                print(f"Testing frozen {arm.upper()} workflow", flush=True)
                await aflow.held_out(
                    root / "search", dataset, arm, rows, args.repeats, args.concurrency
                )
    return report(base)


def main():
    p = parser()
    args = p.parse_args()
    try:
        asyncio.run(run(args))
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
