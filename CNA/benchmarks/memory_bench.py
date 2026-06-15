"""Benchmark: Peak RAM usage during model loading."""
from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from .format_io import write_format, read_format, get_file_size
from .utils import (
    BenchResult,
    ModelConfig,
    create_synthetic_model,
    raw_fp16_size,
    warm_up,
)


def benchmark_memory(
    model_config: ModelConfig,
    formats: List[str],
    cna_bits: float = 3.0,
    sample_interval_ms: float = 5.0,
) -> List[BenchResult]:
    """Benchmark peak RAM usage during loading.

    Uses a background thread to sample RSS at high frequency during load.

    Metrics produced:
    - peak_rss_mb
    - rss_baseline_mb
    - rss_delta_mb (peak - baseline)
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

            baseline_rss = _get_rss_mb()
            peak_rss, samples = _measure_peak_rss(fmt, file_path, sample_interval_ms)

            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="peak_rss_mb",
                value=peak_rss, unit="MB",
            ))
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="rss_baseline_mb",
                value=baseline_rss, unit="MB",
            ))
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="rss_delta_mb",
                value=peak_rss - baseline_rss, unit="MB",
            ))
            results.append(BenchResult(
                format=fmt, model=model_config.name,
                metric="rss_samples",
                value=float(len(samples)), unit="count",
            ))

    return results


def _get_rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except ImportError:
        try:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            if os.name == "nt":
                return usage.ru_maxrss / 1024
            return usage.ru_maxrss / 1024
        except Exception:
            return 0.0


def _measure_peak_rss(fmt: str, path: Path, sample_interval_ms: float):
    """Load a file while sampling RSS in background thread."""
    samples = []
    stop_event = threading.Event()
    peak = [0.0]

    def sampler():
        while not stop_event.is_set():
            rss = _get_rss_mb()
            samples.append(rss)
            if rss > peak[0]:
                peak[0] = rss
            time.sleep(sample_interval_ms / 1000.0)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()

    try:
        read_format(fmt, path)
    finally:
        stop_event.set()
        thread.join(timeout=1.0)

    return peak[0], samples
