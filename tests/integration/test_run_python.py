import asyncio
import os

import pytest

from jev_aflow.operators import run_python


def test_returns_stdout_on_success():
    assert asyncio.run(run_python("print(1 + 1)")) == (True, "2")


def test_returns_the_traceback_on_failure():
    succeeded, error = asyncio.run(run_python("assert 1 == 2"))
    assert not succeeded and error.splitlines()[-1].startswith("AssertionError")


def test_stops_code_that_runs_too_long():
    result = asyncio.run(run_python("while True: pass", timeout=1))
    assert result == (False, "Execution timed out")


def test_child_does_not_get_api_keys(monkeypatch):
    monkeypatch.setenv("OPENCODE_API_KEY", "secret")
    succeeded, out = asyncio.run(run_python("import os; print(sorted(os.environ))"))
    assert succeeded and "API_KEY" not in out


def test_cancelled_caller_leaves_no_child_running():
    async def cancelled() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(run_python("while True: pass", timeout=30), 1)

    asyncio.run(cancelled())
    with pytest.raises(ChildProcessError):  # this process has no children left
        os.waitpid(-1, os.WNOHANG)


def test_no_host_files_network_or_dataset(tmp_path):
    private = tmp_path / "private.txt"
    private.write_text("host")
    script = f"""
import os
assert not os.path.exists({str(private)!r})
assert not os.path.exists({os.path.abspath(".nooa/secrets.yaml")!r})
assert not os.path.exists({os.path.abspath("data/aflow/gsm8k_test.jsonl")!r})
assert not open('/proc/net/route').read().splitlines()[1:]
"""
    assert asyncio.run(run_python(script)) == (True, "")


def test_arm_a_cannot_request_jev():
    from jev_aflow.benchmarks import TEXT_TEMPLATE
    from jev_aflow.operators import available
    from jev_aflow.sandbox import WorkflowError, workflow

    allowed = {op: None for op in available("math", "a")}
    graph = TEXT_TEMPLATE.replace("operator.Custom(", "operator.JevGate(")
    with pytest.raises(WorkflowError, match="JevGate"):
        asyncio.run(workflow(graph, "", "gsm8k", ["Q"], allowed, lambda: 0))
