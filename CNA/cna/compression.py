"""Entropy coding wrapper using zstd compression."""
from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import zstandard as zstd

    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False


ZSTD_DEFAULT_LEVEL = 3
ZSTD_MAX_LEVEL = 22


def compress_zstd(data: bytes, level: int = ZSTD_DEFAULT_LEVEL) -> bytes:
    """Compress data using zstd."""
    if not HAS_ZSTD:
        import zlib
        return zlib.compress(data, level=min(level, 9))
    ctx = zstd.ZstdCompressor(level=level)
    return ctx.compress(data)


def decompress_zstd(data: bytes) -> bytes:
    """Decompress zstd-compressed data."""
    if not HAS_ZSTD:
        import zlib
        return zlib.decompress(data)
    ctx = zstd.ZstdDecompressor()
    return ctx.decompress(data)


def estimate_zstd_ratio(data: bytes, level: int = ZSTD_DEFAULT_LEVEL) -> float:
    """Estimate compression ratio without actually compressing."""
    if not HAS_ZSTD:
        return 0.7
    compressed = compress_zstd(data, level)
    return len(compressed) / max(len(data), 1)


def compress_numpy(
    arr: np.ndarray,
    level: int = ZSTD_DEFAULT_LEVEL,
) -> bytes:
    """Compress a numpy array with zstd."""
    raw = arr.tobytes()
    return compress_zstd(raw, level)


def decompress_numpy(
    data: bytes,
    dtype: np.dtype,
    shape: tuple,
) -> np.ndarray:
    """Decompress data back to a numpy array."""
    raw = decompress_zstd(data)
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def smart_compress(
    data: bytes,
    level: int = ZSTD_DEFAULT_LEVEL,
    min_savings: float = 0.1,
) -> tuple[bytes, bool]:
    """Compress only if it saves at least min_savings ratio.
    
    Returns (compressed_data, was_compressed).
    """
    compressed = compress_zstd(data, level)
    ratio = len(compressed) / max(len(data), 1)
    if ratio > (1.0 - min_savings):
        return data, False
    return compressed, True
