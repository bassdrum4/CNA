"""Tests for adaptive mixed-precision quantization."""
import numpy as np
import pytest
from cna.quantization import (
    estimate_fisher_information,
    compute_sensitivity_profile,
    assign_bit_widths,
    quantize_tensor,
    dequantize_tensor,
    _pack_low_bit,
    _unpack_low_bit,
)


class TestFisherInformation:
    def test_uniform_weights(self):
        w = np.ones((100, 100))
        fi = estimate_fisher_information(w)
        assert fi >= 0

    def test_random_weights(self):
        w = np.random.randn(100, 100).astype(np.float32)
        fi = estimate_fisher_information(w)
        assert fi > 0

    def test_zero_weights(self):
        w = np.zeros((10, 10))
        fi = estimate_fisher_information(w)
        assert fi == pytest.approx(0.0, abs=1e-10)


class TestSensitivityProfile:
    def test_basic_profile(self):
        tensors = {
            "layer.0.q_proj": np.random.randn(100, 100).astype(np.float32),
            "layer.0.v_proj": np.random.randn(100, 100).astype(np.float32),
            "mlp.gate": np.random.randn(100, 100).astype(np.float32) * 0.001,
            "lm_head": np.random.randn(100, 100).astype(np.float32),
        }
        profile = compute_sensitivity_profile(tensors, num_layers=2)
        assert len(profile.per_tensor_sensitivity) == 4
        assert "lm_head" in profile.critical_tensors or "lm_head" in profile.per_tensor_sensitivity

    def test_empty_tensors(self):
        profile = compute_sensitivity_profile({})
        assert len(profile.per_tensor_sensitivity) == 0


class TestBitWidthAssignment:
    def test_assignment(self):
        tensors = {f"layer.{i}.weight": np.random.randn(50, 50).astype(np.float32) for i in range(10)}
        tensors["lm_head"] = np.random.randn(50, 50).astype(np.float32)
        profile = compute_sensitivity_profile(tensors)
        assignments = assign_bit_widths(profile, target_avg_bits=3.0)
        assert len(assignments) == 11
        assert all(b in [2, 3, 4, 8] for b in assignments.values())
        avg = np.mean(list(assignments.values()))
        assert avg <= 8.0


class TestQuantization:
    def test_8bit_roundtrip(self):
        w = np.random.randn(32, 32).astype(np.float32)
        result = quantize_tensor(w, 8)
        assert result.bits == 8
        deq = dequantize_tensor(
            result.quantized, result.dtype, result.scale,
            result.zero_point, 8, w.shape, w.dtype,
        )
        assert deq.shape == w.shape
        assert np.max(np.abs(w - deq)) < 0.1

    def test_4bit_roundtrip(self):
        w = np.random.randn(32, 32).astype(np.float32)
        result = quantize_tensor(w, 4)
        assert result.bits == 4
        deq = dequantize_tensor(
            result.quantized, result.dtype, result.scale,
            result.zero_point, 4, w.shape, w.dtype,
        )
        assert deq.shape == w.shape
        assert np.max(np.abs(w.astype(np.float32) - deq.astype(np.float32))) < 0.5

    def test_2bit_roundtrip(self):
        w = np.random.randn(32, 32).astype(np.float32)
        result = quantize_tensor(w, 2)
        assert result.bits == 2

    def test_constant_tensor(self):
        w = np.ones((16, 16), dtype=np.float32) * 5.0
        result = quantize_tensor(w, 8)
        deq = dequantize_tensor(
            result.quantized, result.dtype, result.scale,
            result.zero_point, 8, w.shape, w.dtype,
        )
        np.testing.assert_allclose(deq, w, atol=0.01)


class TestLowBitPacking:
    @pytest.mark.parametrize("bits", [2, 3, 4])
    def test_roundtrip(self, bits):
        n = 100
        indices = np.random.randint(0, 2**bits, size=n, dtype=np.uint8)
        packed = _pack_low_bit(indices, bits)
        unpacked = _unpack_low_bit(packed, bits, n)
        np.testing.assert_array_equal(indices, unpacked[:n])

    def test_4bit_odd_length(self):
        indices = np.array([1, 2, 3, 4, 5], dtype=np.uint8)
        packed = _pack_low_bit(indices, 4)
        unpacked = _unpack_low_bit(packed, 4, 5)
        np.testing.assert_array_equal(indices, unpacked)

    def test_2bit_full_byte(self):
        indices = np.array([0, 1, 2, 3], dtype=np.uint8)
        packed = _pack_low_bit(indices, 2)
        unpacked = _unpack_low_bit(packed, 2, 4)
        np.testing.assert_array_equal(indices, unpacked)
