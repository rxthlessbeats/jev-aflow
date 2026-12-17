from jev_aflow.operators import sanitize


def test_keeps_what_the_entry_point_reaches():
    code = "import math\nX = 2\ndef unused():\n    return 0\ndef helper(n):\n    return n * X\ndef f(n):\n    return helper(n)"
    kept = sanitize(code, "f")
    assert "def f" in kept and "def helper" in kept and "X = 2" in kept
    assert "unused" not in kept and "import math" in kept


def test_drops_prose_around_code():
    reply = "Sure!\ndef g():\n    return 1\nHope that helps."
    assert sanitize(reply) == "def g():\n    return 1"
