"""Structural delta encoding between transformer layers."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

DELTA_HEADER_FMT = struct.Struct("<IH")
DELTA_HEADER_SIZE = 6  # offset(I) + num_deltas(H)


@dataclass
class DeltaEncodedGroup:
    base_name: str
    base_weights: np.ndarray
    deltas: Dict[str, np.ndarray]
    original_shapes: Dict[str, Tuple[int, ...]]


def compute_weight_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between flattened weight arrays."""
    af = a.astype(np.float32).ravel()
    bf = b.astype(np.float32).ravel()
    norm_a = np.linalg.norm(af)
    norm_b = np.linalg.norm(bf)
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return float(np.dot(af, bf) / (norm_a * norm_b))


def group_tensors_by_layer(
    tensors: Dict[str, np.ndarray],
    num_layers: int,
    layer_pattern: str = "layers.{i}.",
) -> List[Tuple[str, List[str]]]:
    """Group tensors by transformer layer index."""
    groups = {}
    for name in tensors:
        for i in range(num_layers):
            marker = layer_pattern.format(i=i)
            if marker in name:
                if i not in groups:
                    groups[i] = []
                groups[i].append(name)
                break
    result = []
    for i in sorted(groups.keys()):
        result.append((f"layer_{i}", groups[i]))
    return result


def select_base_layer(
    layer_tensor_names: List[str],
    tensors: Dict[str, np.ndarray],
) -> str:
    """Select the base layer (most representative) for delta encoding."""
    best_name = layer_tensor_names[0]
    best_score = -1.0
    for name in layer_tensor_names:
        w = tensors[name]
        sparsity = float(np.mean(np.abs(w) < 1e-6))
        score = 1.0 - sparsity
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def compute_deltas(
    base_weights: np.ndarray,
    target_weights: np.ndarray,
    threshold: float = 0.01,
) -> Tuple[np.ndarray, float]:
    """Compute delta between base and target weights.
    
    Always returns a flat uint8 byte array. If sparse, uses sparse encoding.
    Otherwise, stores raw fp16 delta bytes with a 4-byte header.
    """
    delta = target_weights.astype(np.float32) - base_weights.astype(np.float32)
    sparsity = float(np.mean(np.abs(delta) < threshold))
    n = delta.size
    shape_bytes = np.array(delta.shape, dtype=np.uint16).tobytes()

    if sparsity > 0.85:
        mask = np.abs(delta) >= threshold
        sparse_delta = delta[mask]
        indices = np.where(mask)[0].astype(np.uint32)
        packed = _pack_sparse(delta, indices, sparse_delta)
        header = struct.pack("<BBH", 1, len(delta.shape), 0) + shape_bytes
        return np.frombuffer(header + packed.tobytes(), dtype=np.uint8), sparsity
    else:
        delta_fp16 = delta.astype(np.float16).tobytes()
        header = struct.pack("<BBH", 0, len(delta.shape), 0) + shape_bytes
        return np.frombuffer(header + delta_fp16, dtype=np.uint8), sparsity


def _pack_sparse(
    full_delta: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Pack sparse delta: [num_indices(u32), indices(u32...), values(f16...)]"""
    n = len(indices)
    header = struct.pack("<I", n)
    idx_bytes = indices.tobytes()
    val_bytes = values.astype(np.float16).tobytes()
    return np.frombuffer(header + idx_bytes + val_bytes, dtype=np.uint8)


def reconstruct_delta(
    packed: np.ndarray,
    base_weights: np.ndarray,
    original_shape: Tuple[int, ...],
    original_dtype: np.dtype,
) -> np.ndarray:
    """Reconstruct target weights from base + packed delta."""
    data = packed.tobytes()
    if len(data) < 4:
        return base_weights.copy()

    is_sparse = data[0]
    ndim = data[1]
    shape_size = ndim * 2
    orig_shape = tuple(struct.unpack_from(f"<{ndim}H", data, 4))
    payload = data[4 + shape_size:]

    flat_base = base_weights.astype(np.float32).ravel()

    if is_sparse:
        if len(payload) < 4:
            return base_weights.copy()
        n_indices = struct.unpack_from("<I", payload, 0)[0]
        idx_start = 4
        val_start = idx_start + n_indices * 4
        indices = np.frombuffer(payload[idx_start:idx_start + n_indices * 4], dtype=np.uint32)
        values = np.frombuffer(payload[val_start:val_start + n_indices * 2], dtype=np.float16)
        result = flat_base.copy()
        result[indices] += values.astype(np.float32)
    else:
        delta = np.frombuffer(payload, dtype=np.float16)
        result = flat_base + delta.astype(np.float32)

    return result.reshape(orig_shape).astype(original_dtype)


def delta_encode_group(
    group_name: str,
    tensor_names: List[str],
    tensors: Dict[str, np.ndarray],
    threshold: float = 0.01,
) -> Optional[DeltaEncodedGroup]:
    """Delta-encode a group of layer tensors."""
    if len(tensor_names) < 2:
        return None

    base_name = select_base_layer(tensor_names, tensors)
    base_weights = tensors[base_name]

    deltas = {}
    for name in tensor_names:
        if name == base_name:
            continue
        target = tensors[name]
        if target.shape != base_weights.shape:
            continue
        delta_packed, sparsity = compute_deltas(base_weights, target, threshold)
        if sparsity > 0.5:
            deltas[name] = delta_packed

    if not deltas:
        return None

    return DeltaEncodedGroup(
        base_name=base_name,
        base_weights=base_weights,
        deltas=deltas,
        original_shapes={n: tensors[n].shape for n in tensor_names},
    )


def reconstruct_from_delta(
    group: DeltaEncodedGroup,
    tensors: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Reconstruct all tensors in a delta-encoded group."""
    result = {group.base_name: group.base_weights}
    for name, delta_packed in group.deltas.items():
        if name in group.original_shapes:
            shape = group.original_shapes[name]
            result[name] = reconstruct_delta(
                delta_packed,
                group.base_weights,
                shape,
                tensors.get(name, group.base_weights).dtype,
            )
    return result


def estimate_delta_savings(
    tensors: Dict[str, np.ndarray],
    num_layers: int,
) -> float:
    """Estimate compression ratio from delta encoding (0.0-1.0, lower is better)."""
    groups = group_tensors_by_layer(tensors, num_layers)
    total_original = sum(w.nbytes for w in tensors.values())
    total_deltas = 0

    for group_name, names in groups:
        if len(names) < 2:
            total_deltas += sum(tensors[n].nbytes for n in names)
            continue

        base_name = select_base_layer(names, tensors)
        total_deltas += tensors[base_name].nbytes

        for name in names:
            if name == base_name:
                continue
            if name not in tensors:
                continue
            _, sparsity = compute_deltas(
                tensors[base_name], tensors[name], threshold=0.01
            )
            original_size = tensors[name].nbytes
            estimated_delta_size = original_size * (1 - sparsity * 0.7)
            total_deltas += estimated_delta_size

    for name, w in tensors.items():
        in_group = False
        for _, names in groups:
            if name in names:
                in_group = True
                break
        if not in_group:
            total_deltas += w.nbytes

    return total_deltas / max(total_original, 1)
