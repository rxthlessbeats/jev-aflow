import pytest

from jev_aflow.aflow import (
    RoundResult,
    candidates,
    chosen,
    selection_probabilities,
    utilities,
)


def test_selection_probabilities():
    probabilities = selection_probabilities([0.9, 0.8, 0.5])
    assert abs(sum(probabilities) - 1) < 1e-9
    assert probabilities[0] > probabilities[1] > probabilities[2]
    assert min(probabilities) >= 0.3 / 3  # every candidate keeps at least lambda / n
    assert selection_probabilities([0.7, 0.7]) == [0.5, 0.5]


def test_candidates_keep_the_template():
    runs = [(1, 0.1), (1, 0.3), (2, 0.9), (3, 0.8)]  # (round, score)
    assert candidates(runs, sample=2) == [(2, 0.9), (3, 0.8), (1, 0.2)]
    assert [number for number, _ in candidates(runs, sample=4)] == [2, 3, 1]


def test_without_kappa_parents_are_ranked_by_score_alone():
    means, costs = {1: 0.5, 2: 0.8}, {1: 0.001, 2: 0.1}
    assert utilities(means, costs, kappa=0) is means


def test_kappa_trades_accuracy_points_for_cost():
    means = {1: 0.80, 2: 0.83, 3: 0.0}
    costs = {1: 0.001, 2: 0.004, 3: 0.0}  # round 3 failed on every problem
    ranked = utilities(means, costs, kappa=2)
    # Round 2 is 3 points better and costs four times as much: 3 - 2 * 2 = -1 point.
    assert ranked[1] == 0.80 and ranked[2] == pytest.approx(0.79)
    assert ranked[3] == 0.0  # costing nothing earns no bonus
    assert [r for r, _ in candidates(list(ranked.items()), sample=1)] == [1]
    assert utilities(means, {1: 0.0, 2: 0.0, 3: 0.0}, kappa=2) is means


def run(round_number, cost, right):
    """One validation run that solves the first `right` of ten problems."""
    return RoundResult(
        round=round_number,
        score=right / 10,
        avg_cost=cost,
        scores=[1.0] * right + [0.0] * (10 - right),
    )


def test_the_cheapest_round_near_the_best_score_is_chosen():
    best = run(2, 0.004, right=8)
    assert chosen([run(1, 0.001, right=5), best]) == 2  # round 1 is far below
    assert chosen([best, run(3, 0.001, right=7)]) == 3  # one problem behind, cheaper
    assert chosen([best, run(3, 0.001, right=6)]) == 2  # two behind: 0.2 > 0.13
    assert chosen([best, run(3, 0.009, right=7)]) == 2  # close but dearer
    assert chosen([run(1, 0.001, right=8), run(2, 0.001, right=8)]) == 1  # the earlier
