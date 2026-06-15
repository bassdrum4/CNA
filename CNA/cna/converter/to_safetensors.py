"""CNA → SafeTensors converter for roundtrip verification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from ..metadata import ARCH_NAMES
from ..reader import CNAReader


def to_safetensors(
    cna_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Convert a CNA file back to SafeTensors format.
    
    Args:
        cna_path: Path to .cna file
        output_dir: Directory to write model.safetensors + config.json
    
    Returns:
        Path to the output directory
    """
    cna_path = Path(cna_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with CNAReader(cna_path) as reader:
        tensor_names = reader.list_tensors()
        tensors = reader.get_tensors(tensor_names)
        metadata = reader.metadata()

    _write_safetensors(tensors, output_dir / "model.safetensors")
    _write_config(metadata, output_dir / "config.json")

    return output_dir


def _write_safetensors(tensors: Dict[str, np.ndarray], path: Path):
    try:
        from safetensors.torch import save_file
        import torch

        pt_tensors = {k: torch.from_numpy(v) for k, v in tensors.items()}
        save_file(pt_tensors, str(path))
    except ImportError:
        try:
            from safetensors.numpy import save_file
            save_file(tensors, str(path))
        except ImportError:
            raise ImportError(
                "safetensors package required for conversion. "
                "Install with: pip install safetensors"
            )


def _write_config(metadata, path: Path):
    config = {
        "architectures": [ARCH_NAMES.get(0, metadata.architecture)],
        "vocab_size": metadata.vocab_size,
        "hidden_size": metadata.hidden_size,
        "num_hidden_layers": metadata.num_layers,
        "num_attention_heads": metadata.num_heads,
        "intermediate_size": metadata.intermediate_size,
        "max_position_embeddings": metadata.max_position_embeddings,
        "rope_theta": metadata.rope_base,
        "attention_bias": metadata.attention_bias,
        "tie_word_embeddings": metadata.tie_word_embeddings,
    }
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
