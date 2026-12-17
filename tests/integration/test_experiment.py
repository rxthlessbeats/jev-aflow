"""Exercise the CLI, generated Python, operator isolation, accounting and recovery."""

import asyncio
import csv
import json
from types import SimpleNamespace

import pytest
from nooa.decisions.client import BooleanAnswer, ChoiceAnswer

from jev_aflow import cli, models
from jev_aflow.benchmarks import TEXT_TEMPLATE
from jev_aflow.models import ProviderError


class Provider:
    def __init__(self):
        self.chats = []
        self.requests = []
        self.offered = []
        self.fail_after = None

    async def acall(self, messages):
        if self.fail_after is not None and len(self.chats) >= self.fail_after:
            raise RuntimeError("provider unavailable")
        prompt = messages[0]["content"]
        self.chats.append(prompt)
        if "You are building a Graph" in prompt:
            offered = {
                name for name in ("JevGate", "JevSelect", "JevRoute") if name in prompt
            }
            self.offered.append(offered)
            graph = TEXT_TEMPLATE.replace('instruction=""', 'instruction="fixed"')
            actions = []
            if "JevGate" in offered:
                actions.append(
                    'await operator.JevGate(self.llm)(problem, solution["response"])'
                )
            if "JevSelect" in offered:
                actions.append(
                    'await operator.JevSelect(self.llm)(["3", "4"], problem)'
                )
            if "JevRoute" in offered:
                actions.append(
                    'await operator.JevRoute(self.llm)(problem, {"x":"short","y":"long"})'
                )
            if actions:
                graph = graph.replace(
                    "return solution",
                    "\n        ".join(actions) + "\n        return solution",
                )
            text = f"<modification>edit {len(self.offered)}</modification><graph>{graph}</graph><prompt></prompt>"
        elif "professional Python programmer" in prompt:
            text = "def solve(): return 4"
        elif "solution_letter" in prompt:
            text = "<solution_letter>A</solution_letter>"
        else:
            text = "4" if prompt.startswith("fixed") else "3"
        return SimpleNamespace(
            content=text,
            usage=SimpleNamespace(
                input_tokens=40, cached_input_tokens=10, output_tokens=10
            ),
        )

    async def adecide(self, request):
        self.requests.append(request)
        key = next(iter(request.questions))
        if key == "accept":
            answer = BooleanAnswer(probability_true=0.1)
        else:
            choice = (
                next(k for k, v in request.state["candidates"].items() if v == "4")
                if key == "best"
                else next(iter(request.questions[key].criteria))
            )
            answer = ChoiceAnswer(
                selected=choice, probabilities={choice: 1}, confidence=1
            )
        return SimpleNamespace(answers={key: answer}, usage={"input_tokens": 20})


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    provider = Provider()
    monkeypatch.setattr(models, "client", lambda role: provider)
    monkeypatch.setattr(cli, "client", models.client)

    def settings(role):
        return {
            "model_name": role,
            "price": {
                "input": 1,
                "cached_input": 0.1,
                "output": 0 if role == "jev" else 3,
            },
        }

    monkeypatch.setattr(models, "config", settings)
    monkeypatch.setattr(cli, "config", settings)

    def load(dataset, split):
        return [
            {"question": f"{split} {i}: 2+2?", "answer": "private gold #### 4"}
            for i in range(3 if split == "validate" else 2)
        ]

    monkeypatch.setattr(cli, "load", load)

    def call(action, *args):
        parsed = cli.parser().parse_args(
            [action, "gsm8k", "--run", str(tmp_path), *args]
        )
        return asyncio.run(cli.run(parsed))

    return provider, tmp_path / "gsm8k", call


def read(path):
    return json.loads(path.read_text())


def test_paired_feedback_is_never_sent_to_jev(experiment):
    model, root, call = experiment
    call("fixed", "--limit", "2")
    summary = read(root / "seed_0/fixed/validate/summary.json")
    by_method = summary["methods"]
    assert summary["actual"]["calls"] == 14
    assert summary["actual"]["input_tokens"] == 2 * (4 * 40 + 3 * 20)
    assert by_method["direct"]["score"] == by_method["rule_gate"]["score"] == 0
    assert by_method["jev_gate"]["score"] == by_method["jev_select"]["score"] == 1
    assert by_method["jev_route"]["score"] == by_method["majority"]["score"] == 0
    assert by_method["jev_gate"]["tokens_per_problem"] == 120
    assert by_method["jev_gate"]["by_role"]["jev"]["calls"] == 2
    assert by_method["jev_gate"]["usd_per_1000"] == pytest.approx(0.142)
    assert by_method["gate_select"]["tokens_per_problem"] == 190
    assert summary["gate_improvements"] == 2
    assert all("private gold" not in str(r.state) for r in model.requests)
    assert all(
        set(r.state) == {"problem"} for r in model.requests if "route" in r.questions
    )
    call("fixed", "--limit", "2")
    assert len(model.chats) == 8 and len(model.requests) == 6
    with pytest.raises(ValueError, match="incompatible"):
        call("fixed", "--limit", "3")


def test_search_five_arms_and_held_out(experiment):
    model, root, call = experiment
    args = ("--arms", "a", "b", "c", "d", "e", "--rounds", "1", "--repeats", "2")
    call("search", *args)
    assert model.offered == [
        set(),
        {"JevGate"},
        {"JevSelect"},
        {"JevGate", "JevSelect"},
        {"JevGate", "JevSelect", "JevRoute"},
    ]
    assert not any("test 0:" in q for q in model.chats)
    assert len(model.chats) == (1 + 5) * 6 + 5  # one paid starting workflow per seed
    paths = root / "seed_0/search"
    first = read(paths / "a/summary.json")
    last = read(paths / "e/summary.json")
    assert first["selected"]["jev_rate"] == 0
    assert last["selected_round"] == 2 and last["selected"]["score"] == 1
    assert last["selected"]["jev_calls"] == {
        "JevRoute": 6,
        "JevGate": 6,
        "JevSelect": 6,
    }
    assert last["total"]["calls"] == 6 + 1 + 6 * 4
    assert last["optimizer"]["calls"] == 1
    assert last["total"]["usd"] == pytest.approx(13 * 0.000061 + 18 * 0.000020)
    count = len(model.chats)
    call("search", *args)
    assert len(model.chats) == count
    call("test", "--arms", "e", "--repeats", "2")
    final = read(paths / "e/test/metrics.json")
    assert final["problems"] == 4 and final["score"] == 1
    assert read(paths / "e/summary.json") == last
    assert all(
        r["failure"] is None
        for r in map(
            json.loads, (paths / "e/test/cases.jsonl").read_text().splitlines()
        )
    )
    assert len(call("report")) == 6
    with (root / "rounds.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 10
    with pytest.raises(ValueError, match="frozen"):
        call("search", "--arms", "e", "--rounds", "2", "--repeats", "2")


def test_provider_error_does_not_become_a_wrong_answer(experiment):
    model, root, call = experiment
    args = ("--concurrency", "1", "--arms", "a", "--rounds", "1", "--repeats", "1")
    model.fail_after = 2
    with pytest.raises(ProviderError):
        call("search", *args)
    folder = root / "seed_0/search"
    assert not (folder / "a/summary.json").exists()
    assert len((folder / "template/cases.jsonl").read_text().splitlines()) == 2
    model.fail_after = None
    call("search", *args)
    assert len(model.chats) == 7
    assert read(folder / "a/summary.json")["total"]["calls"] == 7
    (folder / "a/round_2/graph.py").write_text("print('different')")
    with pytest.raises(ValueError, match="Changed workflow"):
        call("test", "--arms", "a")


def test_cannot_test_before_search(experiment):
    _, _, call = experiment
    with pytest.raises(ValueError, match="Complete a search"):
        call("test", "--arms", "a")


@pytest.mark.parametrize("dataset", ["math", "humaneval", "mbpp", "drop", "hotpotqa"])
def test_paired_on_other_benchmarks(dataset, experiment, monkeypatch):
    from jev_aflow.fixed import paired, summarize

    model, _, _ = experiment
    row = {
        "math": {"problem": "2 + 2?", "solution": r"\boxed{4}"},
        "humaneval": {
            "prompt": "def result():",
            "entry_point": "result",
            "canonical_solution": "    return 4",
            "test": "def check(f): assert f()==4",
        },
        "mbpp": {
            "prompt": "def result():",
            "entry_point": "result",
            "code": "def result(): return 4",
            "test": "def check(): assert result()==4",
        },
        "drop": {"context": "two plus two?", "ref_text": "4"},
        "hotpotqa": {"question": "two plus two?", "answer": "4", "context": []},
    }[dataset]

    async def answer(messages):
        text = messages[-1]["content"]
        if "solution_letter" in text:
            output = "<solution_letter>A</solution_letter>"
        elif "professional Python programmer" in text:
            output = "def solve(): return 4"
        elif dataset in {"humaneval", "mbpp"}:
            output = "def result(): return 4"
        elif "thought" in text:
            output = "<answer>4</answer>"
        else:
            output = "4"
        return SimpleNamespace(
            content=output, usage={"input_tokens": 3, "output_tokens": 5}
        )

    monkeypatch.setattr(model, "acall", answer)
    item = asyncio.run(paired(dataset, row, 0, 0, 0))
    assert item["agreement"]
    assert set(item["scores"].values()) == {1.0}
    summary = summarize([item])
    assert summary["methods"]["sc_skip_agreement"]["total"]["calls"] == 3
    assert summary["methods"]["jev_select"]["jev_rate"] == 0
    assert summary["methods"]["sc_ensemble"]["total"]["calls"] == 4
