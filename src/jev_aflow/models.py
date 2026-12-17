"""Only the host contacts the providers. Usage belongs to one problem or one edit."""

import asyncio
import os
from collections.abc import Mapping
from functools import cache

from nooa.decisions import DecisionRequest
from pydantic import BaseModel

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


class ProviderError(RuntimeError):
    """Do not train the optimizer on transport failures."""


@cache
def config(role: str) -> dict:
    from nooa.secrets import load_secrets_into_env
    from nooa.unifiedllm.registry import get_registry_config

    load_secrets_into_env()
    return get_registry_config(role)


@cache
def client(role: str):
    from nooa.unifiedllm import get_decision_model, get_llm_client

    settings = config(role)
    key = settings.get("api_key_env")
    if key and not os.getenv(key):
        raise ProviderError(f"Set {key} in the environment or .nooa/secrets.yaml")
    if role == "jev":
        return get_decision_model(role)
    return get_llm_client(role, extra_headers={"x-opencode-session": "jev-aflow"})


class Usage(BaseModel):
    calls: int = 0
    retries: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    missing_usage: int = 0
    usd: float = 0

    def count(self, usage, price: dict) -> None:
        self.calls += 1
        if not isinstance(usage, Mapping):
            usage = {
                k: getattr(usage, k, None)
                for k in ("input_tokens", "output_tokens", "cached_input_tokens")
            }
        inputs = usage.get("input_tokens", usage.get("prompt_tokens"))
        outputs = usage.get("output_tokens", usage.get("completion_tokens"))
        if inputs is None or (outputs is None and price["output"]):
            self.missing_usage += 1
        inputs, outputs = int(inputs or 0), int(outputs or 0)
        cached = int(usage.get("cached_input_tokens") or 0)
        if not 0 <= cached <= inputs or outputs < 0:
            raise ProviderError("Invalid token counts returned by model")
        self.input_tokens += inputs
        self.cached_input_tokens += cached
        self.output_tokens += outputs
        self.usd += (
            (inputs - cached) * price["input"]
            + cached * price["cached_input"]
            + outputs * price["output"]
        ) / 1e6


def combined(items) -> Usage:
    total = Usage()
    for item in items:
        for field, value in item:
            setattr(total, field, getattr(total, field) + value)
    return total


class LLM:
    def __init__(self, role: str, dataset: str | None = None):
        self.role = role
        self.dataset = dataset
        self.usage: dict[str, Usage] = {}
        self.decisions: list[dict] = []

    async def _request(self, role, send):
        meter = self.usage.setdefault(role, Usage())
        model = client(role)
        for attempt in range(4):
            try:
                response = await send(model)
                break
            except Exception as exc:  # noqa: BLE001 - normalize SDK-specific provider failures
                code = getattr(exc, "status_code", None)
                transient = (
                    code in (408, 429, 500, 502, 503, 504)
                    or isinstance(exc, (TimeoutError, ConnectionError))
                    or type(exc).__name__
                    in {
                        "RateLimitError",
                        "DecisionTransportError",
                        "APIConnectionError",
                    }
                )
                if not transient or attempt == 3:
                    raise ProviderError(
                        f"{role} request failed ({type(exc).__name__}, status {code}). "
                        "Check provider status, access and quota, then resume."
                    ) from None
                meter.retries += 1
                await asyncio.sleep(2 ** (attempt + 1))
        meter.count(response.usage, config(role)["price"])
        return response

    async def __call__(self, prompt: str) -> str:
        reply = await self._request(
            self.role, lambda c: c.acall([{"role": "user", "content": prompt}])
        )
        return reply.content or ""

    async def decide(self, name: str, state: dict, question):
        request = DecisionRequest(state=state, questions={name: question})
        reply = await self._request("jev", lambda c: c.adecide(request))
        return reply.answers[name]
