"""Tests for structural delta encoding."""
import numpy as np
import pytest
from cna.delta_encoding import (
    compute_weight_correlation,
    compute_deltas,
    reconstruct_delta,
    group_tensors_by_layer,
    delta_encode_group,
    reconstruct_from_delta,
    estimate_delta_savings,
)


class TestWeightCorrelation:
    def test_identical_weights(self):
        w = np.random.randn(100).astype(np.float32)
        corr = compute_weight_correlation(w, w)
        assert corr == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal_weights(self):
        a = np.array([1, 0, 0], dtype=np.float32)
        b = np.array([0, 1, 0], dtype=np.float32)
        corr = compute_weight_correlation(a, b)
        assert corr == pytest.approx(0.0, abs=1e-5)

    def test_similar_weights(self):
        w = np.random.randn(1000).astype(np.float32)
        noise = np.random.randn(1000).astype(np.float32) * 0.01
        corr = compute_weight_correlation(w, w + noise)
        assert corr > 0.99


class TestDeltaComputation:
    def test_identical_weights_zero_delta(self):
        w = np.random.randn(100, 100).astype(np.float32)
        packed, sparsity = compute_deltas(w, w, threshold=0.01)
        assert sparsity > 0.99

    def test_different_weights(self):
        base = np.zeros((100, 100), dtype=np.float32)
        target = np.ones((100, 100), dtype=np.float32)
        packed, sparsity = compute_deltas(base, target, threshold=0.01)
        assert sparsity < 0.5

    def test_reconstruction(self):
        base = np.random.randn(100, 100).astype(np.float32)
        target = base + np.random.randn(100, 100).astype(np.float32) * 0.1
        packed, _ = compute_deltas(base, target, threshold=0.01)
        reconstructed = reconstruct_delta(packed, base, target.shape, target.dtype)
        assert reconstructed.shape == target.shape


class TestLayerGrouping:
    def test_grouping(self):
        tensors = {
            "layers.0.self_attn.q_proj": np.zeros((10, 10)),
            "layers.0.self_attn.v_proj": np.zeros((10, 10)),
            "layers.1.self_attn.q_proj": np.zeros((10, 10)),
            "layers.1.self_attn.v_proj": np.zeros((10, 10)),
            "embed_tokens": np.zeros((10, 10)),
        }
        groups = group_tensors_by_layer(tensors, num_layers=2)
        assert len(groups) == 2
        assert len(groups[0][1]) == 2
        assert len(groups[1][1]) == 2


class TestDeltaEncodeGroup:
    def test_encode_group(self):
        tensors = {}
        base = np.random.randn(32, 32).astype(np.float32)
        tensors["layers.0.q_proj"] = base
        tensors["layers.0.v_proj"] = base + np.random.randn(32, 32).astype(np.float32) * 0.01
        tensors["layers.0.k_proj"] = base + np.random.randn(32, 32).astype(np.float32) * 0.001

        group = delta_encode_group(
            "layer_0",
            ["layers.0.q_proj", "layers.0.v_proj", "layers.0.k_proj"],
            tensors,
        )
        assert group is not None
        assert group.base_name == "layers.0.q_proj"

    def test_encode_single_tensor(self):
        tensors = {"layers.0.q_proj": np.random.randn(32, 32).astype(np.float32)}
        group = delta_encode_group("layer_0", ["layers.0.q_proj"], tensors)
        assert group is None


class TestReconstruction:
    def test_full_reconstruction(self):
        tensors = {}
        base = np.random.randn(32, 32).astype(np.float32)
        tensors["layers.0.q_proj"] = base
        tensors["layers.0.v_proj"] = base + np.random.randn(32, 32).astype(np.float32) * 0.01
        tensors["layers.0.k_proj"] = base + np.random.randn(32, 32).astype(np.float32) * 0.001

        group = delta_encode_group(
            "layer_0",
            ["layers.0.q_proj", "layers.0.v_proj", "layers.0.k_proj"],
            tensors,
        )
        reconstructed = reconstruct_from_delta(group, tensors)
        assert "layers.0.q_proj" in reconstructed
        assert reconstructed["layers.0.q_proj"].shape == base.shape


class TestSavingsEstimate:
    def test_estimate(self):
        tensors = {}
        for i in range(4):
            base = np.random.randn(64, 64).astype(np.float32)
            tensors[f"layers.{i}.q_proj"] = base
            tensors[f"layers.{i}.v_proj"] = base + np.random.randn(64, 64).astype(np.float32) * 0.01
        ratio = estimate_delta_savings(tensors, num_layers=4)
        assert ratio < 1.0
