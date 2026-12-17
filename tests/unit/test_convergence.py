from jev_aflow.aflow import TOP, converged


def test_converged_when_the_top_mean_stops_changing():
    rising = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # Top-3 mean becomes 1.2 at round 4 and stays there; five unchanged gaps need six 1.2s.
    flat = [0.1, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0, 0.0]
    assert not converged(rising, patience=5)
    assert converged(flat, patience=5)
    assert not converged(flat, patience=0)
    assert not converged(flat[:-1], patience=5)  # one short of patience
    assert TOP == 3
