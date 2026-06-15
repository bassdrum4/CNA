"""Benchmark: Compression/decompression speed for each format."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np

from cna.safetensors_utils import read_safetensors

from .format_io import write_format, read_format, get_file_size
from .utils import (
    BenchResult,
    ModelConfig,
    create_synthetic_model,
    raw_fp16_size,
    run_with_stats,
    warm_up,
)


def benchmark_compression(
    model_config: ModelConfig,
    model_path: Path,
    formats: List[str],
    cna_bits: float = 3.0,
    runs: int = 5,
) -> List[BenchResult]:
    """Benchmark compression (write) and decompression (read) for each format.

    For CNA: build once, time decompress multiple times (build is too slow to repeat).
    For Safetensors/GGUF: repeat both compress and decompress.
    """
    results: List[BenchResult] = []
    tensors, metadata = read_safetensors(model_path)
    raw_size = raw_fp16_size(tensors)

    warm_up()

    for fmt in formats:
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / f"bench.{fmt}"
            kwargs = {}
            if fmt == "cna":
                kwargs = {"target_bits": cna_bits}

            if fmt == "cna":
                # CNA build is slow (~50s), build once and measure
                import time
                start = time.perf_counter_ns()
                write_format(fmt, tensors, metadata, file_path, **kwargs)
                compress_ms = (time.perf_counter_ns() - start) / 1_000_000
            else:
                def do_compress():
                    write_format(fmt, tensors, metadata, file_path, **kwargs)
                compress_stats = run_with_stats(do_compress, runs=runs, warmup=1)
                compress_ms = compress_stats["mean_ms"]

            file_size = get_file_size(file_path)
            ratio = raw_size / file_size if file_size > 0 else 0
            reduction = (1 - file_size / raw_size) * 100 if raw_size > 0 else 0

            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="compress_time_ms", value=compress_ms, unit="ms",
            ))

            def do_decompress():
                read_format(fmt, file_path)

            decompress_stats = run_with_stats(do_decompress, runs=runs, warmup=1)

            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="decompress_time_ms",
                value=decompress_stats["mean_ms"], unit="ms",
                metadata={"std": decompress_stats["std_ms"]},
            ))

            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="file_size_bytes", value=float(file_size), unit="bytes",
            ))
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="compression_ratio", value=ratio, unit="x",
            ))
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="size_reduction_pct", value=reduction, unit="%",
            ))

    return results


def benchmark_cna_schemes(
    model_config: ModelConfig,
    model_path: Path,
    bits: float = 3.0,
    runs: int = 3,
) -> List[BenchResult]:
    """Benchmark each CNA compression scheme individually on raw data."""
    from cna.compression import compress_zstd, decompress_zstd
    from cna.sparse import sparse_encode, sparse_decode
    from cna.codebook import build_codebook, encode_with_codebook

    tensors, _ = read_safetensors(model_path)
    raw_size = raw_fp16_size(tensors)
    results: List[BenchResult] = []

    warm_up()

    # ZSTD on raw FP16 bytes
    all_bytes = b"".join(t.astype(np.float16).tobytes() for t in tensors.values())

    compressed_zstd = compress_zstd(all_bytes)
    cs = run_with_stats(lambda: compress_zstd(all_bytes), runs=runs, warmup=1)
    ds = run_with_stats(lambda: decompress_zstd(compressed_zstd), runs=runs, warmup=1)
    results.append(BenchResult("cna_zstd", model_config.name, "compress_time_ms", cs["mean_ms"], "ms", {"std": cs["std_ms"]}))
    results.append(BenchResult("cna_zstd", model_config.name, "decompress_time_ms", ds["mean_ms"], "ms", {"std": ds["std_ms"]}))
    results.append(BenchResult("cna_zstd", model_config.name, "file_size_bytes", float(len(compressed_zstd)), "bytes"))
    results.append(BenchResult("cna_zstd", model_config.name, "compression_ratio", raw_size / len(compressed_zstd), "x"))

    # SPARSE_RLE on first few tensors
    for name, t in list(tensors.items())[:1]:
        cs2 = run_with_stats(lambda t=t: sparse_encode(t), runs=runs, warmup=1)
        encoded = sparse_encode(t)
        total_elements = t.size
        ds2 = run_with_stats(lambda e=encoded, te=t, n=total_elements: sparse_decode(e, n, te.dtype), runs=runs, warmup=1)
        results.append(BenchResult("cna_sparse_rle", model_config.name, "compress_time_ms", cs2["mean_ms"], "ms", {"tensor": name}))
        results.append(BenchResult("cna_sparse_rle", model_config.name, "decompress_time_ms", ds2["mean_ms"], "ms", {"tensor": name}))
        break

    # CODEBOOK
    sample_vals = np.concatenate([t.ravel() for t in list(tensors.values())[:5]])
    def codebook_encode():
        cb = build_codebook(sample_vals, num_centroids=16)
        return encode_with_codebook(list(tensors.values())[0], cb)
    codebook_encode()
    cs4 = run_with_stats(codebook_encode, runs=runs, warmup=1)
    results.append(BenchResult("cna_codebook", model_config.name, "compress_time_ms", cs4["mean_ms"], "ms"))

    return results
