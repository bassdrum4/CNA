"""Benchmark: Model loading time with per-stage timing breakdown."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from .format_io import write_format, read_format, get_file_size, list_tensors
from .utils import (
    BenchResult,
    ModelConfig,
    create_synthetic_model,
    raw_fp16_size,
    run_with_stats,
    warm_up,
)


def benchmark_load(
    model_config: ModelConfig,
    formats: List[str],
    cna_bits: float = 3.0,
    runs: int = 5,
) -> List[BenchResult]:
    """Benchmark cold load time for each format.

    Metrics produced:
    - cold_load_time_ms: open -> metadata -> all tensors
    - lazy_load_time_ms: metadata/index only (no tensor decompression)
    - partial_load_time_ms: metadata + first 4 tensors
    - load_throughput_mbs: MB/s during full load
    """
    results: List[BenchResult] = []
    tensors, metadata = create_synthetic_model(model_config)
    raw_size = raw_fp16_size(tensors)

    warm_up()

    for fmt in formats:
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / f"bench.{fmt}"
            kwargs = {"target_bits": cna_bits} if fmt == "cna" else {}
            write_format(fmt, tensors, metadata, file_path, **kwargs)
            file_size = get_file_size(file_path)

            # Cold load: full read
            def full_load():
                read_format(fmt, file_path)

            cold_stats = run_with_stats(full_load, runs=runs, warmup=1)
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="cold_load_time_ms",
                value=cold_stats["mean_ms"], unit="ms",
                metadata={"std": cold_stats["std_ms"]},
            ))

            # Lazy load: metadata/index only
            if fmt == "cna":
                lazy_fn = lambda: _cna_lazy_load(file_path)
            elif fmt == "safetensors":
                lazy_fn = lambda: _safetensors_lazy_load(file_path)
            elif fmt == "gguf":
                lazy_fn = lambda: _gguf_lazy_load(file_path)
            else:
                continue

            lazy_stats = run_with_stats(lazy_fn, runs=runs, warmup=1)
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="lazy_load_time_ms",
                value=lazy_stats["mean_ms"], unit="ms",
                metadata={"std": lazy_stats["std_ms"]},
            ))

            # Partial load: metadata + first 4 tensors
            if fmt == "cna":
                partial_fn = lambda: _cna_partial_load(file_path, 4)
            elif fmt == "safetensors":
                partial_fn = lambda: _safetensors_partial_load(file_path, 4)
            elif fmt == "gguf":
                partial_fn = lambda: _gguf_partial_load(file_path, 4)
            else:
                continue

            partial_stats = run_with_stats(partial_fn, runs=runs, warmup=1)
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="partial_load_time_ms",
                value=partial_stats["mean_ms"], unit="ms",
                metadata={"std": partial_stats["std_ms"], "num_tensors": 4},
            ))

            # Load throughput
            load_time_s = cold_stats["mean_ms"] / 1000.0
            throughput = (file_size / (1024 * 1024)) / load_time_s if load_time_s > 0 else 0
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="load_throughput_mbs",
                value=throughput, unit="MB/s",
            ))

    return results


def _cna_lazy_load(path: Path):
    from cna.reader import CNAReader
    with CNAReader(path) as reader:
        _ = reader.header
        _ = reader.metadata()
        _ = reader.tensor_index()


def _cna_partial_load(path: Path, n: int):
    from cna.reader import CNAReader
    with CNAReader(path) as reader:
        _ = reader.metadata()
        names = reader.list_tensors()[:n]
        for name in names:
            reader.get_tensor(name)


def _safetensors_lazy_load(path: Path):
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as f:
        _ = list(f.keys())


def _safetensors_partial_load(path: Path, n: int):
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as f:
        keys = list(f.keys())[:n]
        for key in keys:
            _ = f.get_tensor(key)


def _gguf_lazy_load(path: Path):
    try:
        import gguf
        reader = gguf.GGUFReader(str(path), "r")
        _ = list(reader.fields.keys())
    except ImportError:
        pass


def _gguf_partial_load(path: Path, n: int):
    try:
        import gguf
        reader = gguf.GGUFReader(str(path), "r")
        count = 0
        for field in reader.fields.values():
            if hasattr(field, "data") and field.data is not None:
                _ = np.array(field.data)
                count += 1
                if count >= n:
                    break
    except ImportError:
        pass
