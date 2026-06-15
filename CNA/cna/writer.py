"""CNA file writer with full compression pipeline."""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .codebook import Codebook, build_codebook, encode_with_codebook
from .compression import compress_zstd, smart_compress
from .delta_encoding import (
    delta_encode_group,
    group_tensors_by_layer,
    reconstruct_from_delta,
)
from .format import (
    HEADER_SIZE,
    TENSOR_ENTRY_SIZE,
    CompressionScheme,
    Dtype,
    DTYPE_SIZES,
    HeaderFlags,
)
from .header import CNAHeader
from .metadata import ModelMetadata
from .quantization import (
    SensitivityProfile,
    assign_bit_widths,
    compute_sensitivity_profile,
    quantize_tensor,
)
from .sparse import estimate_sparsity, sparse_encode
from .tensor_index import TensorIndex, hash_tensor_name


class CNABuilder:
    """Builds a CNA file from raw tensors."""

    def __init__(self, output_path: str | Path):
        self.output_path = Path(output_path)
        self.metadata = ModelMetadata()
        self._tensors: Dict[str, np.ndarray] = {}
        self._tensor_dtypes: Dict[str, np.dtype] = {}
        self._target_avg_bits: float = 3.0
        self._enable_delta_encoding: bool = True
        self._enable_sparse: bool = True
        self._enable_codebook: bool = True
        self._codebook_num_centroids: int = 16

    def set_metadata(self, metadata: ModelMetadata):
        self.metadata = metadata
        return self

    def add_tensor(self, name: str, tensor: np.ndarray):
        self._tensors[name] = tensor.copy()
        self._tensor_dtypes[name] = tensor.dtype
        return self

    def add_tensors(self, tensors: Dict[str, np.ndarray]):
        for name, t in tensors.items():
            self.add_tensor(name, t)
        return self

    def set_target_bits(self, avg_bits: float):
        self._target_avg_bits = avg_bits
        return self

    def set_delta_encoding(self, enabled: bool):
        self._enable_delta_encoding = enabled
        return self

    def set_sparse_encoding(self, enabled: bool):
        self._enable_sparse = enabled
        return self

    def set_codebook_encoding(self, enabled: bool):
        self._enable_codebook = enabled
        return self

    def build(self) -> Path:
        """Write the complete CNA file."""
        flags = HeaderFlags(0)
        all_tensors = dict(self._tensors)
        quant_params: Dict[str, dict] = {}

        profile = compute_sensitivity_profile(all_tensors, self.metadata.num_layers)
        bit_assignments = assign_bit_widths(profile, self._target_avg_bits)

        delta_groups = {}
        if self._enable_delta_encoding and self.metadata.num_layers > 1:
            layer_groups = group_tensors_by_layer(
                all_tensors, self.metadata.num_layers
            )
            for group_name, tensor_names in layer_groups:
                group = delta_encode_group(group_name, tensor_names, all_tensors)
                if group is not None:
                    delta_groups[group_name] = group
                    flags |= HeaderFlags.HAS_DELTA_ENCODING

        codebook = None
        if self._enable_codebook:
            codebook_candidates = []
            for name in all_tensors:
                bits = bit_assignments.get(name, 4)
                if bits <= 3:
                    codebook_candidates.append((name, all_tensors[name]))
            if codebook_candidates:
                all_vals = np.concatenate(
                    [w.ravel() for _, w in codebook_candidates]
                )
                codebook = build_codebook(
                    all_vals, num_centroids=self._codebook_num_centroids
                )
                flags |= HeaderFlags.HAS_CODEBOOK

        data_offset = HEADER_SIZE
        index_size = len(all_tensors) * TENSOR_ENTRY_SIZE
        names_data = self._pack_name_table(all_tensors.keys())
        names_size = len(names_data)
        metadata_packed = self.metadata.pack()
        metadata_size = 4 + len(metadata_packed)
        codebook_size = 0
        if codebook is not None:
            codebook_packed = codebook.pack()
            codebook_size = 4 + len(codebook_packed)
        else:
            codebook_packed = b""

        index_offset = HEADER_SIZE
        names_offset = index_offset + index_size
        metadata_offset = names_offset + names_size
        codebook_offset = metadata_offset + metadata_size if codebook_packed else 0
        data_start = codebook_offset + codebook_size if codebook_offset else metadata_offset + metadata_size

        index = TensorIndex()
        compressed_blocks = {}
        current_offset = data_start

        for name in all_tensors:
            tensor = all_tensors[name]
            original_dtype = self._tensor_dtypes[name]
            bits = bit_assignments.get(name, 4)

            in_delta_group = False
            for gname, group in delta_groups.items():
                if name in group.deltas or name == group.base_name:
                    in_delta_group = True
                    break

            if self._target_avg_bits >= 8:
                raw_fp16 = tensor.astype(np.float16).tobytes()
                compressed_data_full, was_compressed = smart_compress(raw_fp16)
                scheme = CompressionScheme.ZSTD if was_compressed else CompressionScheme.NONE
                dtype_out = Dtype.FP16
                block_size = 0
                compressed_data = compressed_data_full if was_compressed else raw_fp16
            elif in_delta_group:
                scheme = CompressionScheme.DELTA_ZSTD
                dtype_out = Dtype.FP16
                block_size = 0
            elif codebook is not None and bits <= 3:
                scheme = CompressionScheme.CODEBOOK
                dtype_out = Dtype.INT4
                block_size = self._codebook_num_centroids
            elif self._enable_sparse and estimate_sparsity(tensor) > 0.7:
                scheme = CompressionScheme.SPARSE_RLE
                dtype_out = Dtype.FP16
                block_size = 64
            elif bits >= 8:
                raw_fp16 = tensor.astype(np.float16).tobytes()
                compressed_data_full, was_compressed = smart_compress(raw_fp16)
                if was_compressed:
                    scheme = CompressionScheme.ZSTD
                    dtype_out = Dtype.FP16
                    block_size = 0
                    compressed_data = compressed_data_full
                else:
                    scheme = CompressionScheme.NONE
                    dtype_out = Dtype.FP16
                    block_size = 0
                    compressed_data = raw_fp16
                uncompressed_size = tensor.nbytes
                compressed_size = len(compressed_data)
                import zlib
                checksum = zlib.crc32(compressed_data) & 0xFFFFFFFF
                entry = index.add(
                    name=name,
                    dtype=dtype_out,
                    shape=tensor.shape,
                    offset=current_offset,
                    compressed_size=compressed_size,
                    uncompressed_size=uncompressed_size,
                    scheme=scheme,
                    block_size=block_size,
                    checksum=checksum,
                )
                entry.bits_per_element = DTYPE_SIZES.get(dtype_out, 1) * 8
                compressed_blocks[name] = compressed_data
                current_offset += compressed_size
                continue
            else:
                quant_result = quantize_tensor(tensor, bits)
                compressed, was_compressed = smart_compress(
                    quant_result.quantized.tobytes()
                )
                scheme = CompressionScheme.ZSTD if was_compressed else CompressionScheme.NONE
                dtype_out = quant_result.dtype
                block_size = bits

            if scheme == CompressionScheme.DELTA_ZSTD:
                raw = tensor.astype(np.float16).tobytes()
                compressed_data = compress_zstd(raw)
            elif scheme == CompressionScheme.CODEBOOK and codebook is not None:
                from .codebook import encode_with_codebook, CodebookEncoded
                encoded = encode_with_codebook(tensor, codebook)
                index_bits = int(np.ceil(np.log2(codebook.num_entries)))
                n = tensor.size
                packed_indices = _pack_codebook_indices(encoded.indices, index_bits, n)
                compressed_data = packed_indices if isinstance(packed_indices, bytes) else packed_indices.tobytes()
            elif scheme == CompressionScheme.SPARSE_RLE:
                compressed_data = sparse_encode(tensor)
            elif scheme == CompressionScheme.ZSTD:
                quant_result = quantize_tensor(tensor, bits)
                quant_data = quant_result.quantized.tobytes()
                compressed_data = compress_zstd(quant_data)
                params_bytes = struct.pack(
                    "<ff", quant_result.scale, quant_result.zero_point
                )
                compressed_data = params_bytes + compressed_data
                quant_params[name] = {
                    "scale": quant_result.scale,
                    "zero_point": quant_result.zero_point,
                    "bits": bits,
                }
            else:
                compressed_data = tensor.astype(np.float16).tobytes()

            uncompressed_size = tensor.nbytes
            compressed_size = len(compressed_data)

            import zlib
            checksum = zlib.crc32(compressed_data) & 0xFFFFFFFF

            entry = index.add(
                name=name,
                dtype=dtype_out,
                shape=tensor.shape,
                offset=current_offset,
                compressed_size=compressed_size,
                uncompressed_size=uncompressed_size,
                scheme=scheme,
                block_size=block_size,
                checksum=checksum,
            )
            entry.bits_per_element = DTYPE_SIZES.get(dtype_out, 1) * 8
            compressed_blocks[name] = compressed_data
            current_offset += compressed_size

        header = CNAHeader(
            flags=flags,
            tensor_count=len(all_tensors),
            metadata_offset=metadata_offset,
            codebook_offset=codebook_offset,
            data_offset=data_start,
            compression_bitmap=0,
        )

        with open(self.output_path, "wb") as f:
            f.write(header.pack())

            index_data = index.pack()
            f.write(index_data)

            f.write(names_data)

            f.write(struct.pack("<I", len(metadata_packed)))
            f.write(metadata_packed)

            if codebook_packed:
                f.write(struct.pack("<I", len(codebook_packed)))
                f.write(codebook_packed)

            for name in all_tensors:
                f.write(compressed_blocks[name])

        return self.output_path

    def _pack_name_table(self, names) -> bytes:
        """Pack tensor names as a binary table."""
        parts = []
        name_list = list(names)
        parts.append(struct.pack("<I", len(name_list)))
        for name in name_list:
            name_bytes = name.encode("utf-8")
            parts.append(struct.pack("<H", len(name_bytes)))
            parts.append(name_bytes)
        return b"".join(parts)


def _pack_codebook_indices(indices: np.ndarray, index_bits: int, n: int) -> bytes:
    """Vectorized bit-packing for codebook indices."""
    if index_bits == 4:
        packed = np.zeros((n + 1) // 2, dtype=np.uint8)
        even = indices[0::2].astype(np.uint8)
        odd = indices[1::2].astype(np.uint8)
        pair_count = len(odd)
        packed[:pair_count] = even[:pair_count] | (odd << 4)
        if n % 2 == 1:
            packed[-1] = even[-1] | 0xF0
        return packed.tobytes()
    elif index_bits == 2:
        packed = np.zeros((n + 3) // 4, dtype=np.uint8)
        for i in range(0, n, 4):
            chunk = indices[i:i+4].astype(np.uint8)
            val = np.uint8(0)
            for j, idx in enumerate(chunk):
                val |= (idx & 0x3) << (j * 2)
            packed[i // 4] = val
        return packed.tobytes()
    else:
        packed = np.zeros((n * index_bits + 7) // 8, dtype=np.uint8)
        bit_pos = 0
        byte_idx = 0
        for i in range(n):
            val = int(indices[i])
            for b in range(index_bits):
                if byte_idx < len(packed):
                    packed[byte_idx] |= ((val >> b) & 0x1) << bit_pos
                bit_pos += 1
                if bit_pos >= 8:
                    bit_pos = 0
                    byte_idx += 1
        return packed.tobytes()
