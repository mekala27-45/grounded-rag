"""Text embedding.

``FastEmbedEmbedder`` wraps fastembed (ONNX, CPU) for real dense vectors.
``HashingEmbedder`` is a deterministic bag-of-words embedder used in tests so the
suite runs offline (no model download) while still producing *meaningful* cosine
similarity — shared tokens ⇒ higher similarity — so retrieval tests are real.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

_TOKEN = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[NDArray[np.float32]]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, dim: int) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)
        self.dim = dim

    def embed(self, texts: list[str]) -> list[NDArray[np.float32]]:
        return [np.asarray(v, dtype=np.float32) for v in self._model.embed(texts)]


class HashingEmbedder:
    """Deterministic, offline. Hashes tokens into a fixed-width L2-normalized vec."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[NDArray[np.float32]]:
        out: list[NDArray[np.float32]] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for tok in _TOKEN.findall(text.lower()):
                idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim
                vec[idx] += 1.0
            norm = float(np.linalg.norm(vec))
            out.append(vec / norm if norm > 0 else vec)
        return out
