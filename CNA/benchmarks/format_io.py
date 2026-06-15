"""Unified format I/O layer for CNA, Safetensors, and GGUF."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def write_format(
    format_name: str,
    tensors: Dict[str, np.ndarray],
    metadata: Any,
    path: str | Path,
    **kwargs,
) -> Path:
    """Write tensors to the specified format.

    Args:
        format_name: One of 'cna', 'safetensors', 'gguf'
        tensors: Dict of tensor name -> numpy array
        metadata: ModelMetadata for CNA, ignored for others
        path: Output file path
        **kwargs: Format-specific options (e.g. target_bits for CNA)

    Returns:
        Path to the written file
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format_name == "cna":
        return _write_cna(tensors, metadata, path, **kwargs)
    elif format_name == "safetensors":
        return _write_safetensors(tensors, path)
    elif format_name == "gguf":
        return _write_gguf(tensors, path, **kwargs)
    else:
        raise ValueError(f"Unknown format: {format_name}")


def read_format(format_name: str, path: str | Path) -> Dict[str, np.ndarray]:
    """Read tensors from the specified format.

    Returns:
        Dict of tensor name -> numpy array (as float32)
    """
    path = Path(path)

    if format_name == "cna":
        return _read_cna(path)
    elif format_name == "safetensors":
        return _read_safetensors(path)
    elif format_name == "gguf":
        return _read_gguf(path)
    else:
        raise ValueError(f"Unknown format: {format_name}")


def get_file_size(path: str | Path) -> int:
    return Path(path).stat().st_size


def list_tensors(format_name: str, path: str | Path) -> List[str]:
    """List tensor names in a file without loading data."""
    path = Path(path)

    if format_name == "cna":
        from cna.reader import CNAReader
        with CNAReader(path) as reader:
            return reader.list_tensors()
    elif format_name == "safetensors":
        from safetensors import safe_open
        with safe_open(path, framework="numpy") as f:
            return list(f.keys())
    elif format_name == "gguf":
        return _list_gguf_tensors(path)
    else:
        raise ValueError(f"Unknown format: {format_name}")


# --- CNA ---

def _write_cna(
    tensors: Dict[str, np.ndarray],
    metadata: Any,
    path: Path,
    target_bits: float = 3.0,
    delta_encoding: bool = True,
    sparse_encoding: bool = True,
    codebook_encoding: bool = True,
) -> Path:
    from cna.writer import CNABuilder

    builder = CNABuilder(path)
    builder.set_metadata(metadata)
    builder.set_target_bits(target_bits)
    builder.set_delta_encoding(delta_encoding)
    builder.set_sparse_encoding(sparse_encoding)
    builder.set_codebook_encoding(codebook_encoding)
    builder.add_tensors(tensors)
    builder.build()
    return path


def _read_cna(path: Path) -> Dict[str, np.ndarray]:
    from cna.reader import CNAReader

    tensors = {}
    with CNAReader(path) as reader:
        for name in reader.list_tensors():
            tensors[name] = reader.get_tensor(name)
    return tensors


# --- Safetensors ---

def _write_safetensors(tensors: Dict[str, np.ndarray], path: Path) -> Path:
    from safetensors.numpy import save_file

    float32_tensors = {k: v.astype(np.float32) for k, v in tensors.items()}
    save_file(float32_tensors, str(path))
    return path


def _read_safetensors(path: Path) -> Dict[str, np.ndarray]:
    from safetensors import safe_open

    tensors = {}
    with safe_open(str(path), framework="numpy") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key).astype(np.float32)
    return tensors


# --- GGUF ---

def _write_gguf(
    tensors: Dict[str, np.ndarray],
    path: Path,
    arch: str = "llama",
) -> Path:
    try:
        import gguf
    except ImportError:
        raise ImportError("gguf package required. Install with: pip install gguf")

    writer = gguf.GGUFWriter(str(path), arch)

    for name, tensor in tensors.items():
        t = tensor.astype(np.float32)
        writer.add_tensor(name, t)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _read_gguf(path: Path) -> Dict[str, np.ndarray]:
    try:
        import gguf
    except ImportError:
        raise ImportError("gguf package required. Install with: pip install gguf")

    reader = gguf.GGUFReader(str(path), "r")
    tensors = {}
    for field in reader.fields.values():
        if hasattr(field, "data") and field.data is not None:
            tensors[field.name] = np.array(field.data).astype(np.float32)
    return tensors


def _list_gguf_tensors(path: Path) -> List[str]:
    try:
        import gguf
    except ImportError:
        raise ImportError("gguf package required. Install with: pip install gguf")

    reader = gguf.GGUFReader(str(path), "r")
    return [f.name for f in reader.fields.values() if hasattr(f, "data") and f.data is not None]


FORMATS = ["cna", "safetensors"]
FORMATS_WITH_GGUF = ["cna", "safetensors", "gguf"]


def available_formats(include_gguf: bool = False) -> List[str]:
    """Return list of available formats based on installed packages."""
    formats = ["cna"]

    try:
        import safetensors
        formats.append("safetensors")
    except ImportError:
        pass

    if include_gguf:
        try:
            import gguf
            formats.append("gguf")
        except ImportError:
            pass

    return formats
