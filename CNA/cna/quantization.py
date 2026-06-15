"""Adaptive mixed-precision quantization with Fisher Information sensitivity scoring."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .format import Dtype


@dataclass
class QuantizationResult:
    quantized: np.ndarray
    dtype: Dtype
    scale: float
    zero_point: float
    sensitivity: float
    bits: int


@dataclass
class SensitivityProfile:
    per_tensor_sensitivity: Dict[str, float]
    critical_tensors: set
    redundant_tensors: set


def estimate_fisher_information(weights: np.ndarray) -> float:
    w = weights.astype(np.float32)
    return float(np.var(w) * (np.mean(np.abs(w)) + 1e-10))


def compute_sensitivity_profile(
    tensors: Dict[str, np.ndarray],
    num_layers: int = 0,
) -> SensitivityProfile:
    sensitivities = {}
    for name, w in tensors.items():
        sensitivities[name] = estimate_fisher_information(w)

    if not sensitivities:
        return SensitivityProfile({}, set(), set())

    values = list(sensitivities.values())
    p25 = np.percentile(values, 25)
    p75 = np.percentile(values, 75)

    critical = set()
    redundant = set()
    for name, sens in sensitivities.items():
        lower = name.lower()
        is_critical_hint = any(
            k in lower
            for k in ["q_proj", "k_proj", "v_proj", "lm_head", "embed_tokens", "output"]
        )
        is_redundant_hint = any(
            k in lower for k in ["mlp.gate", "mlp.up", "fc1", "fc2"]
        )
        if sens >= p75 or is_critical_hint:
            critical.add(name)
        elif sens <= p25 or is_redundant_hint:
            redundant.add(name)

    return SensitivityProfile(sensitivities, critical, redundant)


def assign_bit_widths(
    profile: SensitivityProfile,
    target_avg_bits: float = 3.0,
) -> Dict[str, int]:
    assignments = {}
    sensitivities = profile.per_tensor_sensitivity
    if not sensitivities:
        return assignments

    values = sorted(sensitivities.values())
    n = len(values)

    for name, sens in sensitivities.items():
        rank = values.index(sens) / max(n - 1, 1)
        if name in profile.critical_tensors:
            assignments[name] = 8
        elif rank >= 0.75:
            assignments[name] = 8
        elif rank >= 0.50:
            assignments[name] = 4
        elif rank >= 0.25:
            assignments[name] = 3
        else:
            assignments[name] = 2

    current_avg = np.mean(list(assignments.values()))
    while current_avg > target_avg_bits + 0.1:
        lowest_key = min(assignments, key=assignments.get)
        if assignments[lowest_key] > 2:
            assignments[lowest_key] -= 1
            current_avg = np.mean(list(assignments.values()))
        else:
            break

    return assignments


def quantize_tensor(
    weights: np.ndarray,
    bits: int,
) -> QuantizationResult:
    w = weights.astype(np.float32)
    n_levels = 2**bits
    w_min = float(np.min(w))
    w_max = float(np.max(w))

    if w_max == w_min:
        scale = 1.0
        zero_point = float(w_min)
        q = np.zeros_like(w, dtype=np.uint8)
    else:
        scale = (w_max - w_min) / (n_levels - 1)
        zero_point = w_min
        q = np.clip(np.round((w - w_min) / scale), 0, n_levels - 1).astype(np.uint8)

    dtype = _bits_to_dtype(bits)
    if bits <= 4:
        packed = _pack_low_bit(q.ravel(), bits)
    else:
        packed = q.astype(np.uint8)

    sensitivity = estimate_fisher_information(weights)
    return QuantizationResult(
        quantized=packed,
        dtype=dtype,
        scale=scale,
        zero_point=zero_point,
        sensitivity=sensitivity,
        bits=bits,
    )


def dequantize_tensor(
    quantized: np.ndarray,
    dtype: Dtype,
    scale: float,
    zero_point: float,
    bits: int,
    original_shape: Tuple[int, ...],
    original_dtype: np.dtype,
) -> np.ndarray:
    if bits <= 4:
        unpacked = _unpack_low_bit(quantized, bits, int(np.prod(original_shape)))
    else:
        unpacked = quantized.astype(np.float32)
    deq = unpacked.astype(np.float32) * scale + zero_point
    return deq.reshape(original_shape).astype(original_dtype)


def _bits_to_dtype(bits: int) -> Dtype:
    mapping = {2: Dtype.INT2, 3: Dtype.INT4, 4: Dtype.INT4, 8: Dtype.UINT8}
    return mapping.get(bits, Dtype.UINT8)


def _pack_low_bit(indices: np.ndarray, bits: int) -> np.ndarray:
    """Vectorized bit packing for 2/3/4-bit quantized indices."""
    n = len(indices)
    if bits == 4:
        packed = np.zeros((n + 1) // 2, dtype=np.uint8)
        even = indices[0::2].astype(np.uint8)
        odd = indices[1::2].astype(np.uint8)
        pair_count = len(odd)
        packed[:pair_count] = even[:pair_count] | (odd << 4)
        if n % 2 == 1:
            packed[-1] = even[-1] | 0xF0
        return packed
    elif bits == 2:
        packed = np.zeros((n + 3) // 4, dtype=np.uint8)
        for i in range(0, n, 4):
            chunk = indices[i:i+4]
            val = np.zeros(1, dtype=np.uint8)[0]
            for j, idx in enumerate(chunk):
                val |= (int(idx) & 0x3) << (j * 2)
            packed[i // 4] = val
        return packed
    elif bits == 3:
        packed_bytes = (n * 3 + 7) // 8
        packed = np.zeros(packed_bytes, dtype=np.uint8)
        bits_buf = 0
        bit_pos = 0
        for i in range(n):
            bits_buf |= (int(indices[i]) & 0x7) << bit_pos
            bit_pos += 3
            while bit_pos >= 8:
                packed_idx = (i * 3) // 8
                if packed_idx < len(packed):
                    packed[packed_idx] = bits_buf & 0xFF
                bits_buf >>= 8
                bit_pos -= 8
        if bit_pos > 0:
            packed_idx = (n * 3) // 8
            if packed_idx < len(packed):
                packed[packed_idx] = bits_buf & 0xFF
        return packed
    return indices.astype(np.uint8)


def _unpack_low_bit(packed: np.ndarray, bits: int, n: int) -> np.ndarray:
    """Vectorized bit unpacking for 2/3/4-bit quantized data."""
    if bits == 4:
        unpacked = np.zeros(n, dtype=np.uint8)
        byte_count = (n + 1) // 2
        available = min(byte_count, len(packed))
        vals = packed[:available]
        pair_count = n // 2
        unpacked[0::2][:pair_count] = vals[:pair_count] & 0x0F
        unpacked[1::2] = (vals[:pair_count] >> 4) & 0x0F
        if n % 2 == 1:
            unpacked[-1] = vals[-1] & 0x0F
        return unpacked[:n]
    elif bits == 2:
        unpacked = np.zeros(n, dtype=np.uint8)
        byte_count = (n + 3) // 4
        available = min(byte_count, len(packed))
        vals = packed[:available]
        for shift in range(4):
            start = shift
            unpacked[start::4] = (vals >> (shift * 2)) & 0x3
        return unpacked[:n]
    elif bits == 3:
        unpacked = np.zeros(n, dtype=np.uint8)
        bits_buf = 0
        bit_pos = 0
        packed_idx = 0
        for i in range(n):
            while bit_pos < 3 and packed_idx < len(packed):
                bits_buf |= int(packed[packed_idx]) << bit_pos
                bit_pos += 8
                packed_idx += 1
            unpacked[i] = bits_buf & 0x7
            bits_buf >>= 3
            bit_pos -= 3
        return unpacked
    return packed[:n].astype(np.uint8)
