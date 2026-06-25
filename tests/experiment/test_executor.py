from alpha.experiment.executor import Executor, LocalExecutor


def _square(x):
    return x * x


def _boom(x):
    if x == 2:
        raise ValueError("boom")
    return x


def _slow_identity(x):
    # Runtime is INVERSELY proportional to x, so larger items finish first.
    # Completion order (5,4,3,2,1) is the reverse of submit order (1,2,3,4,5),
    # which makes this test fail if results are collected by completion order
    # instead of by input index.
    import time

    time.sleep((5 - x) * 0.05)
    return x


def test_local_executor_maps_in_order():
    # 5 workers so all items run concurrently and completion order is driven
    # purely by the per-item sleep, not by worker scheduling.
    ex = LocalExecutor(n_workers=5)
    # Item 5 finishes first, item 1 last; result must still be input order.
    assert ex.map(_slow_identity, [1, 2, 3, 4, 5]) == [1, 2, 3, 4, 5]


def test_local_executor_returns_exception_per_failed_item():
    ex = LocalExecutor(n_workers=2)
    out = ex.map(_boom, [1, 2, 3])
    assert out[0] == 1
    assert isinstance(out[1], Exception)
    assert "boom" in str(out[1])
    assert out[2] == 3


def test_local_executor_default_workers_positive():
    ex = LocalExecutor()
    assert ex.n_workers >= 1


def test_executor_is_abstract():
    import pytest
    with pytest.raises(TypeError):
        Executor()


def test_local_executor_empty_items():
    ex = LocalExecutor(n_workers=2)
    assert ex.map(_square, []) == []


def test_local_executor_rejects_invalid_n_workers():
    import pytest
    with pytest.raises(ValueError):
        LocalExecutor(n_workers=0)
