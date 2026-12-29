"""Packed trellis quantisation for asymmetric retrieval. Yihao WANG.

The document code is a path through 64 states. A transition stores one
bit and emits either one or two reproduction values. The codebook and
start state are fixed, so the compressed index needs no trained tables.
Only the final top-100 scoring pass uses full-precision document vectors.
"""

import numpy as np

from .methods import method


def _codebook():
    # Six projections of the six most recent bits. The state-to-pair map
    # covers all 8 x 8 pairs once. Each sign depends on the newest bit.
    mask = (53, 14, 19, 43, 57, 7)
    bits = np.array([[bin(i & m).count("1") % 2 for m in mask]
                     for i in range(64)], dtype=np.int32)
    # Positive levels of the symmetric eight-level Gaussian quantiser.
    levels = np.array([.24509418, .75600528, 1.34390928, 2.15194567])
    rate = 2.0 / 3.0
    gain = np.sqrt(1.0 - 2.0 ** (-2.0 * rate))
    return np.array([(1 - 2 * bits[:, i]) * gain *
                     levels[bits[:, i + 1] * 2 + bits[:, i + 2]]
                     for i in (0, 3)], dtype=np.float32)


def _schedule(dim):
    # At 2/3 bit per dimension, expose coordinate groups of sizes 1, 2, 1, 2...
    if dim < 1:
        raise ValueError("expected at least one dimension")
    return [(j, j + 1 if j % 3 == 1 and j + 1 < dim else None)
            for j in range(dim) if j % 3 != 2]


def _path(block, schedule, codebook):
    """Viterbi search. Both predecessors of each state emit the same symbol."""
    n = len(block)
    loss = np.full((n, 64), np.inf, dtype=np.float32)
    loss[:, 0] = 0
    survivor = np.empty((len(schedule), n, 32), dtype=bool)
    for i, (j, k) in enumerate(schedule):
        left, right = loss[:, :32], loss[:, 32:]
        survivor[i] = right < left
        best = np.minimum(left, right)
        loss = (block[:, j, None] - codebook[0]) ** 2
        if k is not None:
            loss += (block[:, k, None] - codebook[1]) ** 2
        loss[:, ::2] += best
        loss[:, 1::2] += best

    # The terminal state follows from the stream. No state tag is stored.
    state = np.argmin(loss, axis=1)
    row = np.arange(n)
    bits = np.empty((n, len(schedule)), dtype=np.uint8)
    for i in range(len(schedule) - 1, -1, -1):
        bits[:, i] = state & 1
        parent = state >> 1
        state = parent + 32 * survivor[i, row, parent]
    return np.packbits(bits, axis=1)


def pack(docs):
    """Encode unit document vectors into a byte-aligned uint8 matrix."""
    docs = np.asarray(docs, dtype=np.float32)
    if docs.ndim != 2 or not np.isfinite(docs).all():
        raise ValueError("expected a finite matrix")
    n, dim = docs.shape
    schedule = _schedule(dim)
    codebook = _codebook()
    result = np.empty((n, (len(schedule) + 7) // 8), dtype=np.uint8)
    for start in range(0, n, 512):
        scaled = docs[start:start + 512] * np.float32(np.sqrt(dim))
        result[start:start + 512] = _path(scaled, schedule, codebook)
    return result


def unpack(codes, dim):
    """Recover approximate unit vectors using only packed bytes and the schema."""
    schedule = _schedule(dim)
    if (codes.dtype != np.uint8 or codes.ndim != 2 or
            codes.shape[1] != (len(schedule) + 7) // 8):
        raise ValueError("incorrect code shape or type")
    a, b = _codebook()
    bits = np.unpackbits(codes, axis=1, count=len(schedule))
    state = np.zeros(len(codes), dtype=np.uint8)
    docs = np.empty((len(codes), dim), dtype=np.float32)
    for i, (j, k) in enumerate(schedule):
        state = ((state << 1) | bits[:, i]) & 63
        docs[:, j] = a[state]
        if k is not None:
            docs[:, k] = b[state]
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    return docs


@method("yihao-tcq2of3+rerank", bits=2 / 3)
def tcq_two_of_three(demb, qemb):
    """Two bits per three coordinates followed by exact top-100 reranking."""
    if demb.ndim != 2 or qemb.ndim != 2 or demb.shape[1] != qemb.shape[1]:
        raise ValueError("expected matching document and query dimensions")
    if not len(demb):
        raise ValueError("expected at least one document")
    codes = pack(demb)
    coarse = unpack(codes, demb.shape[1])
    top = min(100, len(demb))
    result = np.full((len(qemb), len(demb)), -1e9, dtype=np.float32)
    for start in range(0, len(qemb), 32):
        batch = qemb[start:start + 32]
        estimate = batch @ coarse.T
        candidates = np.argpartition(-estimate, top - 1, axis=1)[:, :top]
        for j, row in enumerate(candidates):
            result[start + j, row] = demb[row] @ batch[j]
    return result, codes.nbytes / len(codes)
