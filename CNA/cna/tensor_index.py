"""Tensor index management for CNA format."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .format import (
    CompressionScheme,
    Dtype,
    TENSOR_ENTRY_FMT,
    TENSOR_ENTRY_SIZE,
)


@dataclass
class TensorEntry:
    name: str
    name_hash: int
    dtype: Dtype
    shape: Tuple[int, ...]
    offset: int
    compressed_size: int
    uncompressed_size: int
    scheme: CompressionScheme
    block_size: int
    checksum: int

    def pack(self) -> bytes:
        buf = bytearray(TENSOR_ENTRY_SIZE)
        ndim = len(self.shape)
        shape_padded = list(self.shape) + [0] * (8 - ndim)
        struct.pack_into(
            "<Q",
            buf,
            0,
            self.name_hash,
        )
        buf[8] = self.dtype
        buf[9] = ndim
        for i in range(8):
            struct.pack_into("<H", buf, 10 + i * 2, shape_padded[i])
        struct.pack_into("<Q", buf, 26, self.offset)
        struct.pack_into("<I", buf, 34, self.compressed_size)
        struct.pack_into("<I", buf, 38, self.uncompressed_size)
        buf[42] = self.scheme
        struct.pack_into("<H", buf, 43, self.block_size)
        struct.pack_into("<I", buf, 45, self.checksum)
        return bytes(buf)

    @classmethod
    def unpack(cls, data: bytes) -> TensorEntry:
        if len(data) < TENSOR_ENTRY_SIZE:
            raise ValueError(f"Tensor entry too short: {len(data)}")
        name_hash = struct.unpack_from("<Q", data, 0)[0]
        dtype = data[8]
        ndim = data[9]
        shape = tuple(
            struct.unpack_from("<H", data, 10 + i * 2)[0] for i in range(ndim)
        )
        offset = struct.unpack_from("<Q", data, 26)[0]
        compressed_size = struct.unpack_from("<I", data, 34)[0]
        uncompressed_size = struct.unpack_from("<I", data, 38)[0]
        scheme = data[42]
        block_size = struct.unpack_from("<H", data, 43)[0]
        checksum = struct.unpack_from("<I", data, 45)[0]
        return cls(
            name="",
            name_hash=name_hash,
            dtype=Dtype(dtype),
            shape=shape,
            offset=offset,
            compressed_size=compressed_size,
            uncompressed_size=uncompressed_size,
            scheme=CompressionScheme(scheme),
            block_size=block_size,
            checksum=checksum,
        )


def hash_tensor_name(name: str) -> int:
    import xxhash
    return xxhash.xxh64(name.encode("utf-8")).intdigest()


class TensorIndex:
    def __init__(self):
        self.entries: List[TensorEntry] = []
        self._name_map: Dict[str, int] = {}

    def add(
        self,
        name: str,
        dtype: Dtype,
        shape: Tuple[int, ...],
        offset: int,
        compressed_size: int,
        uncompressed_size: int,
        scheme: CompressionScheme,
        block_size: int,
        checksum: int,
    ) -> TensorEntry:
        name_hash = hash_tensor_name(name)
        entry = TensorEntry(
            name=name,
            name_hash=name_hash,
            dtype=dtype,
            shape=shape,
            offset=offset,
            compressed_size=compressed_size,
            uncompressed_size=uncompressed_size,
            scheme=scheme,
            block_size=block_size,
            checksum=checksum,
        )
        self._name_map[name] = len(self.entries)
        self.entries.append(entry)
        return entry

    def get(self, name: str) -> Optional[TensorEntry]:
        idx = self._name_map.get(name)
        if idx is not None:
            return self.entries[idx]
        return None

    def get_by_hash(self, name_hash: int) -> Optional[TensorEntry]:
        for entry in self.entries:
            if entry.name_hash == name_hash:
                return entry
        return None

    def list_names(self) -> List[str]:
        return [e.name for e in self.entries]

    def pack(self) -> bytes:
        return b"".join(e.pack() for e in self.entries)

    @classmethod
    def unpack(cls, data: bytes, count: int) -> TensorIndex:
        idx = cls()
        for i in range(count):
            start = i * TENSOR_ENTRY_SIZE
            entry = TensorEntry.unpack(data[start : start + TENSOR_ENTRY_SIZE])
            idx.entries.append(entry)
        return idx

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)
