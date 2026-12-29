"""Exercises the packed representation and exact candidate scoring."""
import itertools

import numpy as np
import pytest

from bitbudget import METHODS
from bitbudget.yihao_trellis import pack, unpack, _codebook, _schedule


def test_trellis_matches_exhaustive_search():
    dim = 8
    schedule = _schedule(dim)
    a, b = _codebook()
    rng = np.random.default_rng(2)
    docs = rng.normal(size=(3, dim)).astype("f")
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    codes = pack(docs)
    paths = {}
    for path in itertools.product((0, 1), repeat=len(schedule)):
        values = []
        state = 0
        for bit, (_, k) in zip(path, schedule):
            state = (2 * state + bit) % 64
            values.append(a[state])
            if k is not None:
                values.append(b[state])
        paths[np.packbits(path).tobytes()] = np.array(values)
    for vec, row in zip(docs, codes):
        loss = {code: np.square(values - vec * np.sqrt(dim)).sum()
                for code, values in paths.items()}
        assert loss[row.tobytes()] <= min(loss.values()) + 1e-5


@pytest.mark.parametrize("dim", [1, 2, 3, 17, 32, 384])
def test_standalone_unpack(dim):
    rng = np.random.default_rng(3)
    docs = rng.normal(size=(4, dim)).astype("f")
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    codes = pack(docs)
    n_bits = (2 * dim + 2) // 3
    assert codes.nbytes == len(docs) * ((n_bits + 7) // 8)
    reconstructed = unpack(codes.copy(), dim)
    np.testing.assert_allclose(np.linalg.norm(reconstructed, axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(codes[:2], pack(docs[:2]))
    with pytest.raises(ValueError):
        unpack(codes[:, :-1], dim)


def test_retrieval():
    rng = np.random.default_rng(4)
    docs = rng.normal(size=(531, 384)).astype("f")
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = docs[:37].copy()
    result, nbytes = METHODS["yihao-tcq2of3+rerank"](docs, queries)
    assert nbytes == 32
    selected = result > -1e8
    assert np.all(selected.sum(axis=1) == 100)
    np.testing.assert_allclose(result[selected], (queries @ docs.T)[selected], atol=1e-6)
    np.testing.assert_array_equal(result.argmax(axis=1), np.arange(37))


def test_stored_size_has_no_hidden_vector_tags():
    docs = np.eye(384, dtype=np.float32)
    packed = pack(docs)
    raw = packed.tobytes()
    assert len(raw) == 32 * len(docs)
    restored = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32)
    np.testing.assert_array_equal(unpack(restored, 384), unpack(packed, 384))
