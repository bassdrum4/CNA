"""CNA file reader with mmap + parallel decompression."""
from __future__ import annotations

import mmap
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .codebook import Codebook, decode_codebook, CodebookEncoded
from .compression import decompress_zstd
from .delta_encoding import (
    DeltaEncodedGroup,
    reconstruct_delta,
    reconstruct_from_delta,
)
from .format import (
    HEADER_SIZE,
    TENSOR_ENTRY_SIZE,
    CompressionScheme,
    Dtype,
    DTYPE_SIZES,
)
from .header import CNAHeader
from .metadata import ModelMetadata
from .sparse import sparse_decode
from .tensor_index import TensorIndex, TensorEntry, hash_tensor_name


class CNAReader:
    """Memory-mapped CNA file reader with lazy tensor decompression."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = open(self.path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._header = CNAHeader.unpack(bytes(self._mm[:HEADER_SIZE]))
        self._metadata: Optional[ModelMetadata] = None
        self._tensor_index: Optional[TensorIndex] = None
        self._codebook: Optional[Codebook] = None
        self._tensor_cache: Dict[str, np.ndarray] = {}
        self._executor = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)
        self._delta_groups: Dict[str, DeltaEncodedGroup] = {}

    @property
    def header(self) -> CNAHeader:
        return self._header

    def metadata(self) -> ModelMetadata:
        if self._metadata is None and self._header.metadata_offset > 0:
            self._mm.seek(self._header.metadata_offset)
            meta_len_bytes = self._mm.read(4)
            meta_len = struct.unpack("<I", meta_len_bytes)[0]
            meta_data = self._mm.read(meta_len)
            self._metadata = ModelMetadata.unpack(meta_data)
        return self._metadata or ModelMetadata()

    def tensor_index(self) -> TensorIndex:
        if self._tensor_index is None:
            index_start = HEADER_SIZE
            index_size = self._header.tensor_count * TENSOR_ENTRY_SIZE
            index_data = bytes(self._mm[index_start : index_start + index_size])
            self._tensor_index = TensorIndex.unpack(
                index_data, self._header.tensor_count
            )
            names_start = index_start + index_size
            names = self._read_name_table(names_start)
            for i, entry in enumerate(self._tensor_index):
                if i < len(names):
                    entry.name = names[i]
                    self._tensor_index._name_map[entry.name] = i
                else:
                    entry.name = f"tensor_{entry.name_hash:016x}"
        return self._tensor_index

    def _read_name_table(self, offset: int) -> List[str]:
        """Read the tensor name table from the file."""
        self._mm.seek(offset)
        count_bytes = self._mm.read(4)
        if len(count_bytes) < 4:
            return []
        count = struct.unpack("<I", count_bytes)[0]
        names = []
        for _ in range(count):
            len_bytes = self._mm.read(2)
            if len(len_bytes) < 2:
                break
            name_len = struct.unpack("<H", len_bytes)[0]
            name_bytes = self._mm.read(name_len)
            names.append(name_bytes.decode("utf-8"))
        return names

    def codebook(self) -> Optional[Codebook]:
        if self._codebook is None and self._header.codebook_offset > 0:
            self._mm.seek(self._header.codebook_offset)
            cb_len_bytes = self._mm.read(4)
            cb_len = struct.unpack("<I", cb_len_bytes)[0]
            cb_data = self._mm.read(cb_len)
            self._codebook = Codebook.unpack(cb_data)
        return self._codebook

    def list_tensors(self) -> List[str]:
        return self.tensor_index().list_names()

    def tensor_info(self, name: str) -> Optional[TensorEntry]:
        return self.tensor_index().get(name)

    def get_tensor(self, name: str) -> np.ndarray:
        if name in self._tensor_cache:
            return self._tensor_cache[name]

        entry = self.tensor_index().get(name)
        if entry is None:
            raise KeyError(f"Tensor '{name}' not found in CNA file")

        raw_data = bytes(
            self._mm[entry.offset : entry.offset + entry.compressed_size]
        )

        result = self._decompress_tensor(entry, raw_data)
        self._tensor_cache[name] = result
        return result

    def get_tensor_async(self, name: str):
        """Submit tensor loading to thread pool, returns Future."""
        return self._executor.submit(self.get_tensor, name)

    def get_tensors(self, names: List[str]) -> Dict[str, np.ndarray]:
        """Load multiple tensors, using parallel decompression."""
        futures = {name: self.get_tensor_async(name) for name in names}
        return {name: f.result() for name, f in futures.items()}

    def _decompress_tensor(
        self, entry: TensorEntry, raw_data: bytes
    ) -> np.ndarray:
        """Decompress tensor data based on its compression scheme."""
        dtype_map = {
            Dtype.FP32: np.float32,
            Dtype.FP16: np.float16,
            Dtype.BF16: np.float16,
            Dtype.INT8: np.int8,
            Dtype.UINT8: np.uint8,
            Dtype.INT4: np.uint8,
            Dtype.INT2: np.uint8,
            Dtype.NF4: np.uint8,
            Dtype.FP8_E5M2: np.uint8,
            Dtype.FP8_E4M3: np.uint8,
        }
        target_dtype = dtype_map.get(entry.dtype, np.float32)
        shape = entry.shape

        total_elements = 1
        for s in shape:
            total_elements *= s

        if entry.scheme == CompressionScheme.NONE:
            if target_dtype == np.float16:
                arr = np.frombuffer(raw_data, dtype=np.float16)
                return arr.reshape(shape).astype(np.float32)
            elif target_dtype == np.float32:
                arr = np.frombuffer(raw_data, dtype=np.float32)
                return arr.reshape(shape)
            else:
                arr = np.frombuffer(raw_data, dtype=target_dtype)
                return arr.reshape(shape)
        elif entry.scheme == CompressionScheme.ZSTD:
            if entry.bits_per_element > 4:
                data = decompress_zstd(raw_data)
                arr = np.frombuffer(data, dtype=target_dtype)
                if arr.size >= total_elements:
                    return arr[:total_elements].reshape(shape).astype(np.float32)
                return arr.reshape(shape).astype(np.float32)
            else:
                scale = struct.unpack_from("<f", raw_data, 0)[0]
                zero_point = struct.unpack_from("<f", raw_data, 4)[0]
                data = decompress_zstd(raw_data[8:])
                from .quantization import _unpack_low_bit
                unpacked = _unpack_low_bit(
                    np.frombuffer(data, dtype=np.uint8), entry.bits_per_element, total_elements
                )
                deq = unpacked.astype(np.float32) * scale + zero_point
                return deq.reshape(shape)
        elif entry.scheme == CompressionScheme.SPARSE_RLE:
            arr = sparse_decode(raw_data, total_elements, target_dtype)
            return arr.reshape(shape)
        elif entry.scheme == CompressionScheme.CODEBOOK:
            return self._decode_codebook_tensor(entry, raw_data)
        elif entry.scheme == CompressionScheme.DELTA_ZSTD:
            data = decompress_zstd(raw_data)
            arr = np.frombuffer(data, dtype=np.float16)
            if arr.size >= total_elements:
                return arr[:total_elements].reshape(shape).astype(np.float32)
            return arr.reshape(shape).astype(np.float32)
        else:
            data = decompress_zstd(raw_data)
            arr = np.frombuffer(data, dtype=target_dtype)
            return arr.reshape(shape)

    def _decode_codebook_tensor(
        self, entry: TensorEntry, raw_data: bytes
    ) -> np.ndarray:
        """Decode a codebook-encoded tensor."""
        cb = self.codebook()
        if cb is None:
            raise ValueError("Codebook-encoded tensor but no codebook found")

        index_bits = int(np.ceil(np.log2(cb.num_entries)))
        total_elements = 1
        for s in entry.shape:
            total_elements *= s

        index_bytes = (total_elements * index_bits + 7) // 8
        indices_packed = raw_data[:index_bytes]

        packed_arr = np.frombuffer(indices_packed, dtype=np.uint8)
        from .quantization import _unpack_low_bit
        indices = _unpack_low_bit(packed_arr, index_bits, total_elements)

        encoded = CodebookEncoded(
            codebook=cb,
            indices=indices,
            original_shape=entry.shape,
            original_dtype=np.float32,
        )
        return decode_codebook(encoded)

    @property
    def file_size(self) -> int:
        return os.path.getsize(self.path)

    def close(self):
        self._executor.shutdown(wait=False)
        self._mm.close()
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# Add bits_per_element property usage - patched into TensorEntry via monkey-patch
# The reader needs this to handle low-bit quantized tensors
_original_tensor_entry_init = TensorEntry.__init__


def _patched_tensor_entry_init(self, *args, **kwargs):
    _original_tensor_entry_init(self, *args, **kwargs)
    if not hasattr(self, "bits_per_element"):
        self.bits_per_element = DTYPE_SIZES.get(self.dtype, 1) * 8


TensorEntry.__init__ = _patched_tensor_entry_init
