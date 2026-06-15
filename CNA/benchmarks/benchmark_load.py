"""Benchmark: Compare CNA loading times."""
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from cna.metadata import ModelMetadata
from cna.writer import CNABuilder
from cna.reader import CNAReader


def create_test_model(num_layers=12, hidden=768):
    rng = np.random.RandomState(42)
    tensors = {}
    for layer in range(num_layers):
        tensors[f"layers.{layer}.q_proj"] = rng.randn(hidden, hidden).astype(np.float16)
        tensors[f"layers.{layer}.v_proj"] = rng.randn(hidden, hidden).astype(np.float16)
    return tensors


def benchmark_cna_load(cna_path, num_tensors=None):
    """Benchmark CNA file loading."""
    start = time.time()
    with CNAReader(cna_path) as reader:
        names = reader.list_tensors()
        if num_tensors:
            names = names[:num_tensors]
        for name in names:
            reader.get_tensor(name)
    return time.time() - start


def benchmark_cna_lazy(cna_path, num_tensors=5):
    """Benchmark CNA lazy loading (metadata only)."""
    start = time.time()
    with CNAReader(cna_path) as reader:
        _ = reader.list_tensors()
        _ = reader.metadata()
    return time.time() - start


def run_load_benchmark():
    print("=" * 80)
    print("CNA Load Speed Benchmark")
    print("=" * 80)

    configs = [
        {"layers": 6, "hidden": 512, "name": "Small"},
        {"layers": 12, "hidden": 768, "name": "Medium"},
    ]

    for config in configs:
        print(f"\n--- {config['name']} (layers={config['layers']}, hidden={config['hidden']}) ---")
        tensors = create_test_model(config["layers"], config["hidden"])
        metadata = ModelMetadata(
            architecture="llama", vocab_size=100,
            hidden_size=config["hidden"], num_layers=config["layers"],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cna_path = Path(tmpdir) / "test.cna"
            builder = CNABuilder(cna_path)
            builder.set_metadata(metadata)
            builder.set_target_bits(3.0)
            builder.add_tensors(tensors)
            builder.build()

            cna_size = cna_path.stat().st_size
            print(f"CNA file size: {cna_size / 1024:.1f} KB")

            # Lazy load
            times = []
            for _ in range(10):
                times.append(benchmark_cna_lazy(cna_path))
            print(f"Lazy load (metadata only): {np.mean(times)*1000:.2f} ms")

            # Full load
            times = []
            for _ in range(5):
                times.append(benchmark_cna_load(cna_path))
            print(f"Full load (all tensors): {np.mean(times)*1000:.2f} ms")

            # Partial load
            times = []
            for _ in range(10):
                times.append(benchmark_cna_load(cna_path, num_tensors=4))
            print(f"Partial load (4 tensors): {np.mean(times)*1000:.2f} ms")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_load_benchmark()
