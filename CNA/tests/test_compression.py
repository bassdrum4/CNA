"""Tests for compression pipeline."""
import numpy as np
import pytest
from cna.compression import compress_zstd, decompress_zstd, smart_compress
from cna.sparse import (
    sparse_encode,
    sparse_decode,
    detect_sparse_runs,
    estimate_sparsity,
    block_sparsity_profile,
)


class TestZstdCompression:
    def test_roundtrip(self):
        data = b"Hello, World! " * 1000
        compressed = compress_zstd(data)
        decompressed = decompress_zstd(compressed)
        assert decompressed == data
        assert len(compressed) < len(data)

    def test_random_data(self):
        data = np.random.randn(10000).tobytes()
        compressed = compress_zstd(data)
        decompressed = decompress_zstd(compressed)
        assert decompressed == data

    def test_sparse_data(self):
        data = np.zeros(10000, dtype=np.float32).tobytes()
        compressed = compress_zstd(data)
        assert len(compressed) < len(data) * 0.1

    def test_smart_compress_skip(self):
        data = np.random.randn(100).tobytes()
        result, was_compressed = smart_compress(data, min_savings=0.9)
        assert not was_compressed

    def test_smart_compress_apply(self):
        data = np.zeros(10000, dtype=np.float32).tobytes()
        result, was_compressed = smart_compress(data, min_savings=0.1)
        assert was_compressed


class TestSparseRuns:
    def test_all_zeros(self):
        data = np.zeros(100, dtype=np.float32)
        runs = detect_sparse_runs(data)
        assert len(runs) == 1
        assert runs[0].is_zero
        assert runs[0].length == 100

    def test_all_nonzero(self):
        data = np.ones(100, dtype=np.float32)
        runs = detect_sparse_runs(data)
        assert len(runs) == 1
        assert not runs[0].is_zero

    def test_mixed(self):
        data = np.zeros(100, dtype=np.float32)
        data[50] = 1.0
        runs = detect_sparse_runs(data)
        assert len(runs) == 3


class TestSparseEncode:
    def test_roundtrip_zeros(self):
        data = np.zeros(256, dtype=np.float32)
        encoded = sparse_encode(data)
        decoded = sparse_decode(encoded, 256, np.float32)
        np.testing.assert_array_almost_equal(decoded, data)

    def test_roundtrip_nonzero(self):
        data = np.random.randn(256).astype(np.float32)
        encoded = sparse_encode(data)
        decoded = sparse_decode(encoded, 256, np.float32)
        np.testing.assert_array_almost_equal(decoded, data, decimal=1)

    def test_roundtrip_sparse(self):
        data = np.zeros(256, dtype=np.float32)
        data[10] = 1.0
        data[100] = 2.0
        data[200] = 3.0
        encoded = sparse_encode(data)
        decoded = sparse_decode(encoded, 256, np.float32)
        np.testing.assert_array_almost_equal(decoded, data, decimal=1)

    def test_compression_ratio(self):
        data = np.zeros(10000, dtype=np.float32)
        encoded = sparse_encode(data)
        assert len(encoded) < len(data.tobytes()) * 0.5


class TestSparsityEstimate:
    def test_all_zero(self):
        data = np.zeros(1000, dtype=np.float32)
        assert estimate_sparsity(data) == pytest.approx(1.0)

    def test_all_nonzero(self):
        data = np.ones(1000, dtype=np.float32)
        assert estimate_sparsity(data) == pytest.approx(0.0)

    def test_half_sparse(self):
        data = np.zeros(1000, dtype=np.float32)
        data[:500] = 1.0
        assert estimate_sparsity(data) == pytest.approx(0.5)


class TestBlockSparsity:
    def test_profile(self):
        data = np.zeros(256, dtype=np.float32)
        data[0:64] = 1.0
        profile = block_sparsity_profile(data, block_size=64)
        assert len(profile) == 4
        assert profile[0] == pytest.approx(0.0)
        assert profile[1] == pytest.approx(1.0)
