"""Benchmark: Compare CNA file sizes against SafeTensors and GGUF baselines."""
import tempfile
import time
from pathlib import Path

import numpy as np

from cna.metadata import ModelMetadata
from cna.writer import CNABuilder
from cna.reader import CNAReader


def create_model_tensors(
    num_layers: int = 12,
    hidden_size: int = 768,
    intermediate_size: int = 3072,
    vocab_size: int = 32000,
    seed: int = 42,
):
    """Create model-sized tensors for benchmarking."""
    rng = np.random.RandomState(seed)
    tensors = {}

    tensors["embed_tokens.weight"] = rng.randn(vocab_size, hidden_size).astype(np.float16)
    tensors["lm_head.weight"] = rng.randn(vocab_size, hidden_size).astype(np.float16)

    for layer in range(num_layers):
        tensors[f"layers.{layer}.self_attn.q_proj.weight"] = rng.randn(hidden_size, hidden_size).astype(np.float16)
        tensors[f"layers.{layer}.self_attn.k_proj.weight"] = rng.randn(hidden_size, hidden_size).astype(np.float16)
        tensors[f"layers.{layer}.self_attn.v_proj.weight"] = rng.randn(hidden_size, hidden_size).astype(np.float16)
        tensors[f"layers.{layer}.self_attn.o_proj.weight"] = rng.randn(hidden_size, hidden_size).astype(np.float16)
        tensors[f"layers.{layer}.mlp.gate_proj.weight"] = rng.randn(intermediate_size, hidden_size).astype(np.float16)
        tensors[f"layers.{layer}.mlp.up_proj.weight"] = rng.randn(intermediate_size, hidden_size).astype(np.float16)
        tensors[f"layers.{layer}.mlp.down_proj.weight"] = rng.randn(hidden_size, intermediate_size).astype(np.float16)
        tensors[f"layers.{layer}.input_layernorm.weight"] = rng.randn(hidden_size).astype(np.float16)
        tensors[f"layers.{layer}.post_attention_layernorm.weight"] = rng.randn(hidden_size).astype(np.float16)

    return tensors


def benchmark_safetensors_raw(tensors):
    """Write raw FP16 SafeTensors for size comparison."""
    try:
        from safetensors.numpy import save_file
        save_file(tensors, "/tmp/bench_raw.safetensors")
        return Path("/tmp/bench_raw.safetensors").stat().st_size
    except ImportError:
        total = sum(t.nbytes for t in tensors.values())
        return total


def run_size_benchmark():
    """Run the size benchmark."""
    configs = [
        {"name": "Small (125M)", "layers": 12, "hidden": 768, "intermediate": 3072, "vocab": 32000},
        {"name": "Medium (350M)", "layers": 24, "hidden": 1024, "intermediate": 4096, "vocab": 32000},
        {"name": "Large (1B)", "layers": 24, "hidden": 2048, "intermediate": 8192, "vocab": 32000},
    ]

    print("=" * 80)
    print("CNA Size Benchmark")
    print("=" * 80)

    for config in configs:
        print(f"\n--- {config['name']} ---")
        tensors = create_model_tensors(
            num_layers=config["layers"],
            hidden_size=config["hidden"],
            intermediate_size=config["intermediate"],
            vocab_size=config["vocab"],
        )

        total_params = sum(np.prod(t.shape) for t in tensors.values())
        fp16_size = sum(t.nbytes for t in tensors.values())
        print(f"Parameters: {total_params:,.0f}")
        print(f"Raw FP16 size: {fp16_size / 1024 / 1024:.1f} MB")

        with tempfile.TemporaryDirectory() as tmpdir:
            for target_bits in [4.0, 3.0, 2.5]:
                cna_path = Path(tmpdir) / f"test_{target_bits}.cna"
                metadata = ModelMetadata(
                    architecture="llama",
                    vocab_size=config["vocab"],
                    hidden_size=config["hidden"],
                    num_layers=config["layers"],
                    num_heads=config["hidden"] // 64,
                    intermediate_size=config["intermediate"],
                )

                builder = CNABuilder(cna_path)
                builder.set_metadata(metadata)
                builder.set_target_bits(target_bits)
                builder.set_delta_encoding(True)
                builder.set_sparse_encoding(True)
                builder.set_codebook_encoding(True)
                builder.add_tensors(tensors)

                start = time.time()
                builder.build()
                elapsed = time.time() - start

                cna_size = cna_path.stat().st_size
                ratio = cna_size / fp16_size
                print(f"  CNA ({target_bits}b avg): {cna_size / 1024 / 1024:.1f} MB ({ratio:.1%} of FP16, {elapsed:.2f}s)")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_size_benchmark()
