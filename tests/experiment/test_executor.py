from alpha.experiment.executor import Executor, LocalExecutor


def _square(x):
    return x * x


def _boom(x):
    if x == 2:
        raise ValueError("boom")
    return x


def test_local_executor_maps_in_order():
    ex = LocalExecutor(n_workers=2)
    assert ex.map(_square, [1, 2, 3, 4]) == [1, 4, 9, 16]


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
