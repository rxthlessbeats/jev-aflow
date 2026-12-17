"""Executed inside bubblewrap. Only the host implements operators."""

import asyncio
import contextlib
import io
import json
import sys
from types import SimpleNamespace
from typing import Literal


def send(**message):
    print(json.dumps(message), file=sys.__stdout__, flush=True)


class Proxy:
    def __init__(self):
        self.pending = []
        self.cost = 0

    def get_usage_summary(self):
        return {"total_cost": self.cost}

    def flush(self):
        # Calls scheduled together by asyncio.gather run concurrently on the host.
        send(calls=[call for call, _ in self.pending])
        reply = json.loads(sys.stdin.readline())
        self.cost = reply["total_cost"]
        for (_, future), value in zip(self.pending, reply["results"], strict=True):
            future.set_result(value)
        self.pending.clear()

    def operator(self, name):
        async def call(*args, **kwargs):
            loop = asyncio.get_running_loop()
            if not self.pending:
                loop.call_soon(self.flush)
            future = loop.create_future()
            self.pending.append(((name, args, kwargs), future))
            return await future

        return lambda llm: call


async def run(request):
    proxy = Proxy()
    prompts = SimpleNamespace()
    exec(request["prompts"], vars(prompts))  # noqa: S102 - inside bubblewrap
    namespace = {
        "asyncio": asyncio,
        "DatasetType": str,
        "Literal": Literal,
        "prompt_custom": prompts,
        "create_llm_instance": lambda llm_config: proxy,
        "operator": SimpleNamespace(
            **{n: proxy.operator(n) for n in request["operators"]}
        ),
    }
    exec(request["graph"], namespace)  # noqa: S102 - inside bubblewrap
    dataset = request["dataset"]
    graph = namespace["Workflow"](name=dataset, llm_config={}, dataset=dataset)
    answer, _ = await graph(*request["arguments"])
    return answer


if __name__ == "__main__":
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            send(result=asyncio.run(run(json.loads(sys.stdin.readline()))))
    except Exception as error:  # noqa: BLE001 - report any generated graph failure
        send(error=f"{type(error).__name__}: {str(error)[:400]}")
