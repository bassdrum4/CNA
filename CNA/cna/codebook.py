"""Shared weight clustering / codebook for heavily quantized tensors."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

CODEBOOK_HEADER_FMT = struct.Struct("<HI")
CODEBOOK_HEADER_SIZE = 6


@dataclass
class Codebook:
    centroids: np.ndarray
    entry_size: int
    num_entries: int

    def pack(self) -> bytes:
        header = CODEBOOK_HEADER_FMT.pack(self.num_entries, self.entry_size)
        return header + self.centroids.tobytes()

    @classmethod
    def unpack(cls, data: bytes) -> Codebook:
        num_entries, entry_size = CODEBOOK_HEADER_FMT.unpack_from(data, 0)
        centroids = np.frombuffer(
            data[CODEBOOK_HEADER_SIZE : CODEBOOK_HEADER_SIZE + num_entries * entry_size],
            dtype=np.float32,
        ).reshape(num_entries)
        return cls(centroids=centroids, entry_size=entry_size, num_entries=num_entries)


@dataclass
class CodebookEncoded:
    codebook: Codebook
    indices: np.ndarray
    original_shape: Tuple[int, ...]
    original_dtype: np.dtype


def _init_centroids(flat: np.ndarray, num_centroids: int, rng: np.random.RandomState) -> np.ndarray:
    """K-means++ initialization for faster convergence."""
    n = len(flat)
    centroids = np.empty(num_centroids, dtype=np.float32)
    idx = rng.randint(n)
    centroids[0] = flat[idx]

    for i in range(1, num_centroids):
        dists = np.min((flat[:, np.newaxis] - centroids[:i][np.newaxis, :]) ** 2, axis=1)
        probs = dists / dists.sum() if dists.sum() > 0 else np.ones(n) / n
        idx = rng.choice(n, p=probs)
        centroids[i] = flat[idx]

    return centroids


def build_codebook(
    weights: np.ndarray,
    num_centroids: int = 16,
    max_iterations: int = 50,
) -> Codebook:
    """Build a codebook using vectorized k-means clustering."""
    flat = weights.astype(np.float32).ravel()
    n = len(flat)

    if n <= num_centroids:
        centroids = np.sort(np.unique(flat))
        if len(centroids) < num_centroids:
            centroids = np.pad(centroids, (0, num_centroids - len(centroids)), mode="edge")
        return Codebook(centroids=centroids, entry_size=4, num_entries=num_centroids)

    sample_size = min(n, 50000)
    rng = np.random.RandomState(42)
    indices = rng.choice(n, sample_size, replace=False)
    sample = flat[indices]

    centroids = _init_centroids(sample, num_centroids, rng)

    for _ in range(max_iterations):
        diffs = np.abs(sample[:, np.newaxis] - centroids[np.newaxis, :])  # (sample_size, num_centroids)
        assignments = np.argmin(diffs, axis=1)

        new_centroids = np.empty_like(centroids)
        for k in range(num_centroids):
            mask = assignments == k
            if np.any(mask):
                new_centroids[k] = np.mean(sample[mask])
            else:
                new_centroids[k] = centroids[k]

        if np.allclose(centroids, new_centroids, atol=1e-6):
            break
        centroids = new_centroids

    return Codebook(centroids=centroids.astype(np.float32), entry_size=4, num_entries=num_centroids)


def encode_with_codebook(
    weights: np.ndarray,
    codebook: Codebook,
) -> CodebookEncoded:
    """Encode weights using a codebook (nearest centroid)."""
    flat = weights.astype(np.float32).ravel()
    diffs = np.abs(flat[:, np.newaxis] - codebook.centroids[np.newaxis, :])
    indices = np.argmin(diffs, axis=1).astype(np.uint8)
    return CodebookEncoded(
        codebook=codebook,
        indices=indices,
        original_shape=weights.shape,
        original_dtype=weights.dtype,
    )


def decode_codebook(encoded: CodebookEncoded) -> np.ndarray:
    """Decode codebook-encoded weights back to approximate values."""
    values = encoded.codebook.centroids[encoded.indices]
    return values.reshape(encoded.original_shape).astype(encoded.original_dtype)


def codebook_distortion(
    original: np.ndarray,
    codebook: Codebook,
) -> float:
    flat = original.astype(np.float32).ravel()
    diffs = np.abs(flat[:, np.newaxis] - codebook.centroids[np.newaxis, :])
    indices = np.argmin(diffs, axis=1)
    reconstructed = codebook.centroids[indices]
    return float(np.mean((flat - reconstructed) ** 2))


def merge_codebooks(codebooks: List[Codebook], target_entries: int = 16) -> Codebook:
    all_centroids = np.concatenate([cb.centroids for cb in codebooks])
    if len(all_centroids) <= target_entries:
        return Codebook(
            centroids=all_centroids[:target_entries],
            entry_size=4,
            num_entries=target_entries,
        )
    return build_codebook(all_centroids, num_centroids=target_entries)


def estimate_codebook_ratio(
    weights: np.ndarray,
    num_centroids: int = 16,
) -> float:
    flat = weights.astype(np.float32).ravel()
    n = len(flat)
    raw_size = n * 2
    codebook_size = num_centroids * 4 + 6
    index_bits = int(np.ceil(np.log2(num_centroids)))
    index_size = (n * index_bits + 7) // 8
    total = codebook_size + index_size
    return total / max(raw_size, 1)
