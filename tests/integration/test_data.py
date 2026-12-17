import pytest

from jev_aflow.data import load

# Search count, test count, and problem identifier in the released AFlow files.
SPLITS = {
    "drop": (200, 800, "id"),
    "gsm8k": (264, 1055, "id"),
    "hotpotqa": (200, 800, "_id"),
    "humaneval": (33, 131, "task_id"),
    "math": (119, 486, "problem"),
    "mbpp": (86, 341, "task_id"),
}


@pytest.mark.parametrize("name", sorted(SPLITS))
def test_released_search_and_test_partitions(name):
    search_count, test_count, key = SPLITS[name]
    search, test = load(name, "validate"), load(name, "test")
    assert (len(search), len(test)) == (search_count, test_count)
    assert {row[key] for row in search}.isdisjoint(row[key] for row in test)


@pytest.mark.parametrize("name", ["humaneval", "mbpp"])
def test_code_benchmarks_have_public_tests(name):
    row = load(name, "public_test")[0]
    assert row["entry_point"] and isinstance(row["test"], list)
