"""SafeTensors → CNA converter."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..metadata import ModelMetadata, NAME_TO_ARCH
from ..tensor_index import TensorIndex
from ..writer import CNABuilder


def from_safetensors(
    model_dir: str | Path,
    output_path: str | Path,
    target_bits: float = 3.0,
    config_path: Optional[str | Path] = None,
) -> Path:
    """Convert a SafeTensors model directory to CNA format.
    
    Args:
        model_dir: Directory containing model.safetensors and config.json
        output_path: Output .cna file path
        target_bits: Target average bits per parameter
        config_path: Optional custom config.json path
    
    Returns:
        Path to the created .cna file
    """
    model_dir = Path(model_dir)
    output_path = Path(output_path)

    safetensors_file = _find_safetensors(model_dir)
    if safetensors_file is None:
        raise FileNotFoundError(f"No .safetensors file found in {model_dir}")

    if config_path is None:
        config_path = model_dir / "config.json"
    else:
        config_path = Path(config_path)

    metadata = _load_config(config_path) if config_path.exists() else ModelMetadata()

    tensors = _load_safetensors(safetensors_file)

    builder = CNABuilder(output_path)
    builder.set_metadata(metadata)
    builder.set_target_bits(target_bits)
    builder.add_tensors(tensors)
    builder.build()

    return output_path


def _find_safetensors(model_dir: Path) -> Optional[Path]:
    candidates = list(model_dir.glob("*.safetensors"))
    if candidates:
        return candidates[0]
    return None


def _load_safetensors(path: Path) -> Dict[str, np.ndarray]:
    try:
        from safetensors import safe_open
        tensors = {}
        with safe_open(path, framework="numpy") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors
    except ImportError:
        raise ImportError(
            "safetensors package required for conversion. "
            "Install with: pip install safetensors"
        )


def _load_config(config_path: Path) -> ModelMetadata:
    with open(config_path, "r") as f:
        config = json.load(f)

    meta = ModelMetadata()
    arch = config.get("architectures", ["unknown"])[0]
    meta.architecture = arch.lower().replace("model", "").replace("forcausal", "")
    meta.vocab_size = config.get("vocab_size", 0)
    meta.hidden_size = config.get("hidden_size", 0)
    meta.num_layers = config.get("num_hidden_layers", 0)
    meta.num_heads = config.get("num_attention_heads", 0)
    meta.intermediate_size = config.get("intermediate_size", 0)
    meta.max_position_embeddings = config.get("max_position_embeddings", 0)
    meta.rope_base = config.get("rope_theta", 10000.0)
    meta.attention_bias = config.get("attention_bias", False)
    meta.tie_word_embeddings = config.get("tie_word_embeddings", False)

    return meta
