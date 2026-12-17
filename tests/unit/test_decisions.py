import asyncio
from types import SimpleNamespace

import pytest

from jev_aflow import models
from jev_aflow.models import LLM, Usage
from jev_aflow.operators import JevGate, JevRoute, JevSelect


@pytest.mark.parametrize("candidates", [["7"], ["answer 7", "7.0"], ["1,234", "1234"]])
def test_select_skips_unanimous_answers(candidates):
    llm = LLM("executor", "gsm8k")
    result = asyncio.run(JevSelect(llm)(candidates, "Q"))
    assert result["response"] == candidates[0]
    assert llm.usage == {} and llm.decisions[0]["skipped"]


def test_validate_decision_outputs(monkeypatch):
    async def decide(name, state, question):
        return SimpleNamespace(selected="invalid", probability_true=float("nan"))

    llm = LLM("executor", "gsm8k")
    monkeypatch.setattr(llm, "decide", decide)
    with pytest.raises(ValueError, match="probability"):
        asyncio.run(JevGate(llm)("Q", "draft"))
    with pytest.raises(ValueError, match="nonempty"):
        asyncio.run(JevSelect(llm)([], "Q"))
    with pytest.raises(ValueError, match="unknown candidate"):
        asyncio.run(JevSelect(llm)(["draft", "other"], "Q"))
    with pytest.raises(ValueError, match="unknown route"):
        asyncio.run(JevRoute(llm)("Q", {"first": "simple", "second": "hard"}))


def test_missing_and_cached_token_accounting():
    price = {"input": 2, "cached_input": 1, "output": 4}
    usage = Usage()
    usage.count(None, price)
    usage.count(
        {"input_tokens": 10, "cached_input_tokens": 5, "output_tokens": 10}, price
    )
    assert usage.missing_usage == 1 and usage.calls == 2
    assert usage.usd == pytest.approx(55 / 1e6)
    assert usage.input_tokens == 10


def test_retry_transient_error(monkeypatch):
    class RateLimitError(Exception):
        pass

    calls = []

    async def acall(messages):
        calls.append(messages)
        if len(calls) == 1:
            raise RateLimitError
        return SimpleNamespace(content="ok", usage=None)

    async def wait(seconds):
        assert seconds == 2

    monkeypatch.setattr(asyncio, "sleep", wait)
    monkeypatch.setattr(models, "client", lambda role: SimpleNamespace(acall=acall))
    monkeypatch.setattr(
        models,
        "config",
        lambda role: {"price": {"input": 1, "cached_input": 1, "output": 1}},
    )
    llm = LLM("executor")
    assert asyncio.run(llm("hello")) == "ok"
    assert llm.usage["executor"].retries == 1 and len(calls) == 2
