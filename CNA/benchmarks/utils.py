"""Shared utilities for the CNA benchmark suite."""
from __future__ import annotations

import csv
import json
import os
import struct
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from huggingface_hub import snapshot_download

CACHE_DIR = Path("~/.cache/cna_benchmarks").expanduser()

SEED = 42


@dataclass
class ModelConfig:
    name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_heads: int

    @property
    def approx_params(self) -> int:
        per_layer = (
            4 * self.hidden_size * self.hidden_size
            + 2 * self.hidden_size * self.intermediate_size
            + 4 * self.hidden_size
        )
        embed = self.vocab_size * self.hidden_size
        return self.num_layers * per_layer + 2 * embed


MODEL_CONFIGS = {
    "TinyLlama-1.1B": ModelConfig(
        name="TinyLlama-1.1B",
        num_layers=16,
        hidden_size=2048,
        intermediate_size=5632,
        vocab_size=32000,
        num_heads=32,
    ),
    "Qwen2.5-0.5B": ModelConfig(
        name="Qwen2.5-0.5B",
        num_layers=24,
        hidden_size=896,
        intermediate_size=4864,
        vocab_size=151936,
        num_heads=14,
    ),
    "Qwen2.5-1.5B": ModelConfig(
        name="Qwen2.5-1.5B",
        num_layers=28,
        hidden_size=1536,
        intermediate_size=8320,
        vocab_size=151936,
        num_heads=12,
    ),
    "SmolLM2": ModelConfig(
        name="SmolLM2",
        num_layers=16, # Placeholder, need to verify
        hidden_size=1024, # Placeholder, need to verify
        intermediate_size=2816, # Placeholder, need to verify
        vocab_size=32000, # Placeholder, need to verify
        num_heads=16, # Placeholder, need to verify
    ),
    "Phi-3 Mini": ModelConfig(
        name="Phi-3 Mini",
        num_layers=32,
        hidden_size=3072,
        intermediate_size=8192,
        vocab_size=32064,
        num_heads=32,
    ),
}


MODEL_REPOS = {
    "TinyLlama-1.1B": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
    "SmolLM2": "smol-ai/SmolLM-2B-Instruct", # This is a placeholder, might need to adjust based on actual model name
    "Phi-3 Mini": "microsoft/Phi-3-mini-4k-instruct",
}


def download_model(model_name: str) -> Path:
    """Download and cache a model from Hugging Face Hub."""
    repo_id = MODEL_REPOS[model_name]
    print(f"Downloading {repo_id}...")
    local_dir = CACHE_DIR / model_name
    snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)
    return local_dir


def create_synthetic_model(config: ModelConfig, seed: int = SEED) -> Tuple[Dict[str, np.ndarray], Any]:
    """Generate model-sized tensors for benchmarking.

    Returns:
        Tuple of (tensors dict, ModelMetadata)
    """
    from cna.metadata import ModelMetadata

    rng = np.random.RandomState(seed)
    tensors: Dict[str, np.ndarray] = {}

    tensors["embed_tokens.weight"] = rng.randn(config.vocab_size, config.hidden_size).astype(np.float16)
    tensors["lm_head.weight"] = rng.randn(config.vocab_size, config.hidden_size).astype(np.float16)
    tensors["model.norm.weight"] = rng.randn(config.hidden_size).astype(np.float16)

    for layer in range(config.num_layers):
        prefix = f"model.layers.{layer}"
        tensors[f"{prefix}.self_attn.q_proj.weight"] = rng.randn(config.hidden_size, config.hidden_size).astype(np.float16)
        tensors[f"{prefix}.self_attn.k_proj.weight"] = rng.randn(config.hidden_size, config.hidden_size).astype(np.float16)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = rng.randn(config.hidden_size, config.hidden_size).astype(np.float16)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = rng.randn(config.hidden_size, config.hidden_size).astype(np.float16)
        tensors[f"{prefix}.mlp.gate_proj.weight"] = rng.randn(config.intermediate_size, config.hidden_size).astype(np.float16)
        tensors[f"{prefix}.mlp.up_proj.weight"] = rng.randn(config.intermediate_size, config.hidden_size).astype(np.float16)
        tensors[f"{prefix}.mlp.down_proj.weight"] = rng.randn(config.hidden_size, config.intermediate_size).astype(np.float16)
        tensors[f"{prefix}.input_layernorm.weight"] = rng.randn(config.hidden_size).astype(np.float16)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = rng.randn(config.hidden_size).astype(np.float16)

    metadata = ModelMetadata(
        architecture="llama",
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        intermediate_size=config.intermediate_size,
    )

    return tensors, metadata


def get_peak_rss_mb() -> float:
    """Get current process RSS in MB."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        if os.name == "nt":
            return usage.ru_maxrss / 1024
        return usage.ru_maxrss / 1024


@contextmanager
def timer():
    """Context manager that yields a list to accumulate elapsed nanoseconds."""
    elapsed = [0.0]
    start = time.perf_counter_ns()
    try:
        yield elapsed
    finally:
        elapsed[0] = time.perf_counter_ns() - start


def elapsed_ms(ns: float) -> float:
    return ns / 1_000_000


def elapsed_s(ns: float) -> float:
    return ns / 1_000_000_000


def warm_up():
    """Run dummy compress/decompress to prime caches."""
    import zstandard as zstd
    data = np.random.randn(1024).astype(np.float16).tobytes()
    ctx = zstd.ZstdCompressor(level=3)
    dctx = zstd.ZstdDecompressor()
    compressed = ctx.compress(data)
    dctx.decompress(compressed)


def run_with_stats(fn: Callable, runs: int = 5, warmup: int = 2) -> Dict[str, float]:
    """Run a function multiple times and return timing statistics.

    Returns dict with mean_ms, std_ms, min_ms, max_ms, all_ms.
    """
    for _ in range(warmup):
        fn()

    times_ms = []
    for _ in range(runs):
        start = time.perf_counter_ns()
        fn()
        elapsed = (time.perf_counter_ns() - start) / 1_000_000
        times_ms.append(elapsed)

    arr = np.array(times_ms)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "all_ms": times_ms,
    }


@dataclass
class BenchResult:
    format: str
    model: str
    metric: str
    value: float
    unit: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def save_results_csv(results: List[BenchResult], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["format", "model", "metric", "value", "unit", "metadata"])
        for r in results:
            writer.writerow([r.format, r.model, r.metric, r.value, r.unit, json.dumps(r.metadata)])


def save_results_json(results: List[BenchResult], path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(r) for r in results]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def results_to_dict(results: List[BenchResult]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Organize results as format -> model -> metric -> value."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in results:
        out.setdefault(r.format, {}).setdefault(r.model, {})[r.metric] = r.value
    return out


def raw_fp16_size(tensors: Dict[str, np.ndarray]) -> int:
    """Total raw FP16 size in bytes."""
    return sum(t.nbytes for t in tensors.values())


def total_params(tensors: Dict[str, np.ndarray]) -> int:
    return int(sum(np.prod(t.shape) for t in tensors.values()))
