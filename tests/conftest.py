import pytest


@pytest.fixture
def canned():
    """Stands in for calling a workflow: `canned(answer)` returns that answer and a cost."""

    def make(answer):
        async def run(*args):
            return answer, 0.5

        return run

    return make
