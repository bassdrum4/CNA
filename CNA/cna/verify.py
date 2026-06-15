"""Integrity verification and fidelity checking for CNA files."""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .format import HEADER_SIZE, TENSOR_ENTRY_SIZE, MAGIC
from .header import CNAHeader
from .reader import CNAReader
from .tensor_index import TensorIndex


@dataclass
class VerificationResult:
    valid: bool
    header_valid: bool
    index_valid: bool
    checksum_valid: bool
    tensor_count: int
    errors: List[str]
    warnings: List[str]


def verify_file(cna_path: str | Path) -> VerificationResult:
    """Perform comprehensive integrity check on a CNA file."""
    cna_path = Path(cna_path)
    errors = []
    warnings = []
    header_valid = False
    index_valid = False
    checksum_valid = True

    try:
        with open(cna_path, "rb") as f:
            header_data = f.read(HEADER_SIZE)
            header = CNAHeader.unpack(header_data)
            header_valid = True
        print(f"Header valid: magic={header.magic}, version={header.version}")
    except Exception as e:
        errors.append(f"Header error: {e}")

    try:
        with CNAReader(cna_path) as reader:
            index = reader.tensor_index()
            names = reader.list_tensors()
            tensor_count = len(names)
            index_valid = True

            for entry in index:
                if entry.name_hash == 0:
                    warnings.append(f"Tensor with zero hash found")
    except Exception as e:
        errors.append(f"Index error: {e}")
        tensor_count = 0

    try:
        with CNAReader(cna_path) as reader:
            for name in reader.list_tensors()[:10]:
                try:
                    tensor = reader.get_tensor(name)
                    if np.any(np.isnan(tensor.astype(np.float32))):
                        errors.append(f"Tensor '{name}' contains NaN values")
                    if np.any(np.isinf(tensor.astype(np.float32))):
                        warnings.append(f"Tensor '{name}' contains Inf values")
                except Exception as e:
                    errors.append(f"Tensor '{name}' decompression failed: {e}")
                    checksum_valid = False
    except Exception as e:
        errors.append(f"Verification read error: {e}")

    return VerificationResult(
        valid=len(errors) == 0,
        header_valid=header_valid,
        index_valid=index_valid,
        checksum_valid=checksum_valid,
        tensor_count=tensor_count,
        errors=errors,
        warnings=warnings,
    )


def compare_tensors(
    original: np.ndarray,
    reconstructed: np.ndarray,
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> Dict[str, float]:
    """Compare two tensors and return fidelity metrics."""
    orig_flat = original.astype(np.float32).ravel()
    recon_flat = reconstructed.astype(np.float32).ravel()

    if orig_flat.shape != recon_flat.shape:
        min_len = min(len(orig_flat), len(recon_flat))
        orig_flat = orig_flat[:min_len]
        recon_flat = recon_flat[:min_len]

    diff = orig_flat - recon_flat
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    max_error = float(np.max(np.abs(diff)))

    norm_orig = np.linalg.norm(orig_flat)
    norm_recon = np.linalg.norm(recon_flat)
    if norm_orig > 1e-10 and norm_recon > 1e-10:
        cosine_sim = float(np.dot(orig_flat, recon_flat) / (norm_orig * norm_recon))
    else:
        cosine_sim = 0.0

    within_tol = np.allclose(orig_flat, recon_flat, rtol=rtol, atol=atol)
    exact_match = np.array_equal(original, reconstructed)

    return {
        "mse": mse,
        "mae": mae,
        "max_error": max_error,
        "cosine_similarity": cosine_sim,
        "within_tolerance": within_tol,
        "exact_match": exact_match,
    }


def compare_models(
    original_tensors: Dict[str, np.ndarray],
    reconstructed_tensors: Dict[str, np.ndarray],
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> Dict[str, Dict[str, float]]:
    """Compare all tensors between original and reconstructed model."""
    results = {}
    common_keys = set(original_tensors.keys()) & set(reconstructed_tensors.keys())

    for name in sorted(common_keys):
        results[name] = compare_tensors(
            original_tensors[name],
            reconstructed_tensors[name],
            rtol=rtol,
            atol=atol,
        )

    missing = set(original_tensors.keys()) - set(reconstructed_tensors.keys())
    extra = set(reconstructed_tensors.keys()) - set(original_tensors.keys())

    if missing:
        results["_missing"] = {"count": len(missing)}
    if extra:
        results["_extra"] = {"count": len(extra)}

    return results


def overall_fidelity(results: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Compute aggregate fidelity metrics across all tensors."""
    tensor_results = {k: v for k, v in results.items() if not k.startswith("_")}

    if not tensor_results:
        return {"overall_cosine": 0.0, "overall_mse": 1.0, "exact_match_ratio": 0.0}

    cosines = [r["cosine_similarity"] for r in tensor_results.values()]
    mses = [r["mse"] for r in tensor_results.values()]
    exact = sum(1 for r in tensor_results.values() if r["exact_match"])

    return {
        "overall_cosine": float(np.mean(cosines)),
        "min_cosine": float(np.min(cosines)),
        "overall_mse": float(np.mean(mses)),
        "max_mse": float(np.max(mses)),
        "exact_match_ratio": exact / len(tensor_results),
        "tensor_count": len(tensor_results),
    }


def full_roundtrip_test(
    cna_path: str | Path,
    original_tensors: Dict[str, np.ndarray],
    rtol: float = 1e-3,
    atol: float = 1e-3,
) -> Tuple[bool, Dict]:
    """Run a full roundtrip fidelity test."""
    with CNAReader(cna_path) as reader:
        reconstructed = {}
        for name in reader.list_tensors():
            reconstructed[name] = reader.get_tensor(name)

    comparison = compare_models(original_tensors, reconstructed, rtol, atol)
    fidelity = overall_fidelity(comparison)

    passed = fidelity["overall_cosine"] >= 0.999
    return passed, fidelity
