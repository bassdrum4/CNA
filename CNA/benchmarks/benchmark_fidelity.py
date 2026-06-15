"""Benchmark: Compare model fidelity across formats."""
import tempfile
import time
from pathlib import Path

import numpy as np

from cna.metadata import ModelMetadata
from cna.writer import CNABuilder
from cna.reader import CNAReader
from cna.verify import compare_tensors, overall_fidelity


def create_test_model(num_layers=4, hidden=64):
    rng = np.random.RandomState(42)
    tensors = {}
    for layer in range(num_layers):
        base = rng.randn(hidden, hidden).astype(np.float32) * 0.1
        tensors[f"layers.{layer}.q_proj"] = base.copy()
        tensors[f"layers.{layer}.v_proj"] = base + rng.randn(hidden, hidden).astype(np.float32) * 0.01
    return tensors


def run_fidelity_benchmark():
    print("=" * 80)
    print("CNA Fidelity Benchmark")
    print("=" * 80)

    original = create_test_model()
    metadata = ModelMetadata(
        architecture="llama", vocab_size=100,
        hidden_size=64, num_layers=4,
    )

    print(f"\nModel: {len(original)} tensors")
    total_params = sum(np.prod(t.shape) for t in original.values())
    print(f"Total parameters: {total_params:,.0f}")

    with tempfile.TemporaryDirectory() as tmpdir:
        for target_bits in [8.0, 4.0, 3.0, 2.5]:
            print(f"\n--- Target: {target_bits} bits avg ---")

            cna_path = Path(tmpdir) / f"fidelity_{target_bits}.cna"
            builder = CNABuilder(cna_path)
            builder.set_metadata(metadata)
            builder.set_target_bits(target_bits)
            builder.set_delta_encoding(True)
            builder.set_sparse_encoding(True)
            builder.set_codebook_encoding(True)
            builder.add_tensors(original)

            start = time.time()
            builder.build()
            build_time = time.time() - start
            cna_size = cna_path.stat().st_size
            raw_size = sum(t.nbytes for t in original.values())
            print(f"  Build time: {build_time*1000:.1f} ms")
            print(f"  File size: {cna_size / 1024:.1f} KB ({cna_size/raw_size:.1%} of raw)")

            with CNAReader(cna_path) as reader:
                all_results = {}
                for name in reader.list_tensors():
                    loaded = reader.get_tensor(name)
                    if name in original:
                        metrics = compare_tensors(original[name], loaded)
                        all_results[name] = metrics

                agg = overall_fidelity(all_results)
                print(f"  Cosine similarity: {agg['overall_cosine']:.6f}")
                print(f"  Min cosine: {agg['min_cosine']:.6f}")
                print(f"  Overall MSE: {agg['overall_mse']:.8f}")
                print(f"  Exact match: {agg['exact_match_ratio']:.1%}")

                status = "PASS" if agg["overall_cosine"] >= 0.999 else "FAIL"
                print(f"  Status: {status}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_fidelity_benchmark()
