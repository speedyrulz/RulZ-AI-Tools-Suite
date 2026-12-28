"""Splitting a person while a scan runs: the many small looks of _tree don't wake the threads of the matrix product,
and the groups are the ones that product gave."""
import numpy as np
import pytest

from rulz import clustering
from test_clustering import _unit


class _Watched(np.ndarray):
    """An array that counts what is worked out with it, by the name of the NumPy function."""
    calls: dict[str, int] = {}

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kw):
        _Watched.calls[ufunc.__name__] = _Watched.calls.get(ufunc.__name__, 0) + 1
        plain = [np.asarray(x) if isinstance(x, _Watched) else x for x in inputs]
        if out is not None:
            kw["out"] = tuple(np.asarray(x) if isinstance(x, _Watched) else x for x in out)
        res = getattr(ufunc, method)(*plain, **kw)
        return res.view(_Watched) if isinstance(res, np.ndarray) and out is None else res


def _faces(seed, n=160):
    """A few people, each with looks of their own, some faces twice, and strangers."""
    rng = np.random.default_rng(seed)
    people = rng.normal(size=(4, 32))
    vecs = people[rng.integers(0, 4, n)] + rng.normal(scale=0.8, size=(n, 32))
    return _unit(np.concatenate([vecs, vecs[:10], rng.normal(size=(20, 32))]))


def _with_matmul(monkeypatch, *args):
    with monkeypatch.context() as m:
        m.setattr(clustering.np, "vecdot", lambda a, b: a @ b)
        return clustering._tree(*args)


def _same_groups(n, a, b):
    for level in np.arange(0.2, 1.0, 0.05):
        assert np.array_equal(clustering._cut(n, a, level), clustering._cut(n, b, level))


def test_looking_for_the_most_alike_is_not_a_matrix_product_each_time():
    vecs = _faces(1).view(_Watched)
    _Watched.calls = {}
    joins = clustering._tree(vecs, 0.2)
    assert len(joins[0]) > 100
    assert _Watched.calls.get("matmul", 0) == 0  # one for each look before: about three for each face
    assert _Watched.calls["vecdot"] >= len(vecs)


@pytest.mark.parametrize("seed", range(6))
def test_the_groups_are_the_ones_the_matrix_product_gave(seed, monkeypatch):
    vecs = _faces(seed)
    joins, before = clustering._tree(vecs, 0.2), _with_matmul(monkeypatch, vecs, 0.2)
    assert np.allclose(np.sort(joins[0]), np.sort(before[0]), atol=1e-5)
    _same_groups(len(vecs), joins, before)


def test_also_with_faces_that_must_stay_apart(monkeypatch):
    vecs = _faces(7)
    apart = np.array([[0, 160], [3, 40], [5, 5 + 160], [12, 99]])  # 160.. are the same faces as 0..
    joins, before = clustering._tree(vecs, 0.2, apart), _with_matmul(monkeypatch, vecs, 0.2, apart)
    _same_groups(len(vecs), joins, before)
    label = clustering._cut(len(vecs), joins, 0)
    assert all(label[a] != label[b] for a, b in apart)


@pytest.mark.parametrize("vecs", [np.empty((0, 32), np.float32), _faces(2)[:1], _faces(2)[:2],
                                  np.repeat(_faces(2)[:1], 5, axis=0)], ids=["none", "one", "two", "five the same"])
def test_also_of_hardly_any_faces(vecs, monkeypatch):
    joins, before = clustering._tree(vecs, 0.2), _with_matmul(monkeypatch, vecs, 0.2)
    assert len(joins[0]) == len(before[0])
    _same_groups(len(vecs), joins, before)
    if len(vecs) == 5:
        assert set(clustering._cut(5, joins, 0.99)) == {0}
