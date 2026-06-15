"""Benchmark: Streaming and random tensor access performance."""
from __future__ import annotations

import random
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from .format_io import write_format, read_format, get_file_size, list_tensors
from .utils import (
    BenchResult,
    ModelConfig,
    SEED,
    create_synthetic_model,
    raw_fp16_size,
    run_with_stats,
    warm_up,
)


def benchmark_streaming(
    model_config: ModelConfig,
    formats: List[str],
    cna_bits: float = 3.0,
    runs: int = 5,
) -> List[BenchResult]:
    """Benchmark streaming and random access patterns.

    Metrics produced:
    - sequential_read_time_ms
    - sequential_throughput_mbs
    - random_access_time_ms (avg per tensor)
    - first_n_stream_time_ms (for various N)
    """
    results: List[BenchResult] = []
    tensors, metadata = create_synthetic_model(model_config)
    raw_size = raw_fp16_size(tensors)

    warm_up()
    rng = random.Random(SEED)

    for fmt in formats:
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / f"bench.{fmt}"
            kwargs = {"target_bits": cna_bits} if fmt == "cna" else {}
            write_format(fmt, tensors, metadata, file_path, **kwargs)
            file_size = get_file_size(file_path)
            tensor_names = list_tensors(fmt, file_path)
            num_tensors = len(tensor_names)

            # Sequential read
            def seq_read():
                _read_tensors_sequential(fmt, file_path, tensor_names)

            seq_stats = run_with_stats(seq_read, runs=runs, warmup=1)
            seq_throughput = (file_size / (1024 * 1024)) / (seq_stats["mean_ms"] / 1000) if seq_stats["mean_ms"] > 0 else 0

            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="sequential_read_time_ms",
                value=seq_stats["mean_ms"], unit="ms",
                metadata={"std": seq_stats["std_ms"], "num_tensors": num_tensors},
            ))
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="sequential_throughput_mbs",
                value=seq_throughput, unit="MB/s",
            ))

            # Random access
            if num_tensors > 0:
                num_random = min(20, num_tensors)
                random_indices = rng.sample(range(num_tensors), num_random)
                random_names = [tensor_names[i] for i in random_indices]

                def rand_access():
                    _read_tensors_random(fmt, file_path, random_names)

                rand_stats = run_with_stats(rand_access, runs=runs, warmup=1)
                avg_per_tensor = rand_stats["mean_ms"] / num_random

                results.append(BenchResult(
                    format=fmt, model=model_config.name,
                    metric="random_access_time_ms",
                    value=avg_per_tensor, unit="ms",
                    metadata={"std": rand_stats["std_ms"], "num_accesses": num_random},
                ))

            # First-N streaming
            for fraction in [0.01, 0.05, 0.10, 0.25, 1.0]:
                n = max(1, int(num_tensors * fraction))
                first_n = tensor_names[:n]

                def first_n_load(names=first_n):
                    _read_tensors_sequential(fmt, file_path, names)

                fn_stats = run_with_stats(first_n_load, runs=runs, warmup=1)
                results.append(BenchResult(
                    format=fmt, model=model_config.name,
                    metric="first_n_stream_time_ms",
                    value=fn_stats["mean_ms"], unit="ms",
                    metadata={"fraction": fraction, "n_tensors": n},
                ))

    return results


def _read_tensors_sequential(fmt: str, path: Path, names: List[str]):
    """Read tensors sequentially in order."""
    if fmt == "cna":
        from cna.reader import CNAReader
        with CNAReader(path) as reader:
            for name in names:
                reader.get_tensor(name)
    elif fmt == "safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="numpy") as f:
            for name in names:
                _ = f.get_tensor(name)
    elif fmt == "gguf":
        _read_gguf_tensors(path, names)


def _read_tensors_random(fmt: str, path: Path, names: List[str]):
    """Read tensors in random order."""
    if fmt == "cna":
        from cna.reader import CNAReader
        with CNAReader(path) as reader:
            for name in names:
                reader.get_tensor(name)
    elif fmt == "safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="numpy") as f:
            for name in names:
                _ = f.get_tensor(name)
    elif fmt == "gguf":
        _read_gguf_tensors(path, names)


def _read_gguf_tensors(path: Path, names: List[str]):
    try:
        import gguf
        import numpy as np
        reader = gguf.GGUFReader(str(path), "r")
        name_set = set(names)
        for field in reader.fields.values():
            if hasattr(field, "data") and field.data is not None and field.name in name_set:
                _ = np.array(field.data)
    except ImportError:
        pass
