"""Sparse block detection and RLE encoding for near-zero weight blocks."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

SPARSE_BLOCK_SIZE = 64
NEAR_ZERO_THRESHOLD = 1e-6


@dataclass
class SparseRun:
    start: int
    length: int
    is_zero: bool


def detect_sparse_runs(
    data: np.ndarray,
    threshold: float = NEAR_ZERO_THRESHOLD,
) -> List[SparseRun]:
    """Detect runs of near-zero values using vectorized diff-based approach."""
    flat = data.astype(np.float32).ravel()
    n = len(flat)
    if n == 0:
        return []

    is_zero = np.abs(flat) < threshold
    changes = np.diff(is_zero.astype(np.int8))
    change_indices = np.where(changes != 0)[0] + 1

    boundaries = np.concatenate([[0], change_indices, [n]])
    runs = []
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        length = end - start
        if length > 0:
            runs.append(SparseRun(start=int(start), length=int(length), is_zero=bool(is_zero[start])))
    return runs


def sparse_encode(
    data: np.ndarray,
    threshold: float = NEAR_ZERO_THRESHOLD,
    block_size: int = SPARSE_BLOCK_SIZE,
) -> bytes:
    """Encode a numpy array using sparse RLE for near-zero blocks."""
    flat = data.astype(np.float32).ravel()
    n = len(flat)
    parts = []

    num_blocks = (n + block_size - 1) // block_size
    parts.append(struct.pack("<I", num_blocks))

    for b in range(num_blocks):
        start = b * block_size
        end = min(start + block_size, n)
        block = flat[start:end]
        block_n = end - start

        near_zero_count = int(np.sum(np.abs(block) < threshold))
        zero_ratio = near_zero_count / block_n

        if zero_ratio >= 1.0:
            parts.append(struct.pack("<BH", 1, block_n))
        elif zero_ratio > 0.5:
            nonzero_mask = np.abs(block) >= threshold
            indices = np.where(nonzero_mask)[0].astype(np.uint16)
            values = block[nonzero_mask].astype(np.float16)
            parts.append(struct.pack("<BH", 2, len(indices)))
            parts.append(indices.tobytes())
            parts.append(values.tobytes())
        else:
            parts.append(struct.pack("<B", 0))
            parts.append(block.astype(np.float16).tobytes())

    return b"".join(parts)


def sparse_decode(
    encoded: bytes,
    original_n: int,
    original_dtype: np.dtype,
    block_size: int = SPARSE_BLOCK_SIZE,
) -> np.ndarray:
    """Decode sparse-encoded data back to a numpy array."""
    pos = 0
    num_blocks = struct.unpack_from("<I", encoded, pos)[0]
    pos += 4

    result = np.zeros(original_n, dtype=np.float32)
    for b in range(num_blocks):
        if pos >= len(encoded):
            break
        tag = encoded[pos]
        pos += 1
        block_start = b * block_size

        if tag == 1:
            run_length = struct.unpack_from("<H", encoded, pos)[0]
            pos += 2
        elif tag == 2:
            num_nonzero = struct.unpack_from("<H", encoded, pos)[0]
            pos += 2
            indices = np.frombuffer(encoded[pos : pos + num_nonzero * 2], dtype=np.uint16)
            pos += num_nonzero * 2
            values = np.frombuffer(encoded[pos : pos + num_nonzero * 2], dtype=np.float16)
            pos += num_nonzero * 2
            end = min(block_start + len(indices), original_n)
            actual_len = end - block_start
            abs_indices = block_start + indices[:actual_len].astype(np.int64)
            valid = abs_indices < original_n
            result[abs_indices[valid]] = values[:actual_len][valid].astype(np.float32)
        elif tag == 0:
            block_len = min(block_size, original_n - block_start)
            values = np.frombuffer(
                encoded[pos : pos + block_len * 2], dtype=np.float16
            )
            pos += block_len * 2
            result[block_start : block_start + block_len] = values.astype(np.float32)

    return result.reshape(-1).astype(original_dtype)


def estimate_sparsity(data: np.ndarray, threshold: float = NEAR_ZERO_THRESHOLD) -> float:
    flat = data.astype(np.float32).ravel()
    return float(np.mean(np.abs(flat) < threshold))


def block_sparsity_profile(
    data: np.ndarray,
    block_size: int = SPARSE_BLOCK_SIZE,
    threshold: float = NEAR_ZERO_THRESHOLD,
) -> List[float]:
    flat = data.astype(np.float32).ravel()
    n = len(flat)
    profile = []
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = flat[start:end]
        profile.append(float(np.mean(np.abs(block) < threshold)))
    return profile
