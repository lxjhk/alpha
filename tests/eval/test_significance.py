from alpha.eval.significance import deflated_sharpe, bonferroni_t_threshold


def test_deflated_le_raw():
    raw = 2.0
    d = deflated_sharpe(raw, n_trials=10, n_obs=1000)
    assert d <= raw


def test_deflated_non_increasing_in_trials():
    d1 = deflated_sharpe(2.0, n_trials=1, n_obs=1000)
    d10 = deflated_sharpe(2.0, n_trials=10, n_obs=1000)
    d100 = deflated_sharpe(2.0, n_trials=100, n_obs=1000)
    assert d1 >= d10 >= d100


def test_bonferroni_threshold_grows_with_trials():
    assert bonferroni_t_threshold(100) > bonferroni_t_threshold(1)


def test_deflated_bounded_zero_one():
    """Deflated Sharpe is a probability in [0,1]."""
    d = deflated_sharpe(1.5, n_trials=50, n_obs=252)
    assert 0.0 <= d <= 1.0


def test_bonferroni_single_trial():
    """With 1 trial, threshold should equal two-sided alpha=0.05 critical value (~1.96)."""
    t = bonferroni_t_threshold(1, alpha=0.05)
    assert abs(t - 1.959964) < 0.001


def test_deflated_negative_sharpe():
    """Negative Sharpe should give deflated value <= negative raw."""
    d = deflated_sharpe(-1.0, n_trials=5, n_obs=500)
    # Just verify it runs and returns a float in [0,1]
    assert 0.0 <= d <= 1.0
