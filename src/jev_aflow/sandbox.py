"""Isolate generated code and workflow control flow from keys, datasets and the network."""

import asyncio
import json
import sys
import sysconfig
from contextlib import asynccontextmanager
from functools import cache
from pathlib import Path

from jev_aflow.models import ProviderError

LIMIT = 2 * 1024 * 1024
BOOT = """
import resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
resource.setrlimit(resource.RLIMIT_AS, (768 << 20, 768 << 20))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
sys.path.insert(0, '/packages')
"""


class WorkflowError(RuntimeError):
    pass


@cache
def command():
    args = [
        "bwrap",
        "--unshare-all",
        "--unshare-user",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/usr",
        "/usr",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--size",
        str(32 << 20),
        "--tmpfs",
        "/tmp",
        "--chdir",
        "/tmp",
    ]
    for path in ("/lib", "/lib64"):
        if Path(path).exists():
            args += ["--ro-bind", path, path]
    prefix = Path(sys.base_prefix)
    if not prefix.is_relative_to("/usr"):
        args += ["--ro-bind", str(prefix), str(prefix)]
    site = Path(sysconfig.get_path("purelib"))
    for pattern in ("sympy", "mpmath", "antlr4", "antlr4_python3_runtime-*.dist-info"):
        for directory in site.glob(pattern):
            args += ["--ro-bind", str(directory), f"/packages/{directory.name}"]
    return [*args, str(Path(sys.executable).resolve()), "-IBS", "-c"]


@asynccontextmanager
async def process(script):
    child = await asyncio.create_subprocess_exec(
        *command(),
        BOOT + script,
        env={"PATH": "/usr/bin"},
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        limit=LIMIT,
    )
    try:
        yield child
    finally:
        if child.returncode is None:
            try:
                child.kill()
            except ProcessLookupError:
                pass
        await child.communicate()


async def run_python(code: str, timeout: float = 15) -> tuple[bool, str]:
    async with process(
        "exec(compile(sys.stdin.read(), '<solution>', 'exec'))"
    ) as child:
        child.stdin.write(code.encode())
        child.stdin.close()
        try:
            async with asyncio.timeout(timeout):
                data = bytearray()
                while chunk := await child.stdout.read(65536):
                    data.extend(chunk)
                    if len(data) > LIMIT:
                        return False, "Output limit exceeded"
                return await child.wait() == 0, data.decode(errors="replace").strip()
        except TimeoutError:
            return False, "Execution timed out"


async def check():
    ok, output = await run_python("print(4)")
    if not ok or output != "4":
        raise RuntimeError(f"Bubblewrap is required for generated code. {output[:300]}")


WORKER = Path(__file__).with_name("worker.py").read_text()


async def workflow(graph, prompts, dataset, args, operators, cost):
    """Mediate operator calls from a single sandboxed workflow invocation."""
    request = {
        "graph": graph,
        "prompts": prompts,
        "dataset": dataset,
        "arguments": args,
        "operators": list(operators),
    }

    async def invoke(call):
        name, positional, keywords = call
        if name not in operators:
            raise WorkflowError(f"Unavailable operator: {name}")
        return await operators[name](*positional, **keywords)

    async with process(WORKER) as child:
        left = 32
        while True:
            child.stdin.write((json.dumps(request) + "\n").encode())
            line = await child.stdout.readline()
            try:
                message = json.loads(line)
            except (ValueError, UnicodeError):
                raise WorkflowError(
                    "Workflow exited without a valid response"
                ) from None
            if "error" in message:
                raise WorkflowError(message["error"])
            if "result" in message:
                answer = message["result"]
                if not isinstance(answer, str):
                    raise WorkflowError("Workflow must return a string answer")
                return answer
            calls = message["calls"]
            if not 1 <= len(calls) <= left:
                raise WorkflowError("Operator call limit exceeded")
            left -= len(calls)
            results = await asyncio.gather(
                *(invoke(c) for c in calls), return_exceptions=True
            )

            for result in results:
                if isinstance(result, ProviderError):
                    raise result
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            request = {"results": results, "total_cost": cost()}
