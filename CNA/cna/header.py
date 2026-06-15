"""CNA binary header read/write."""
from __future__ import annotations

import struct
from dataclasses import dataclass

from .format import MAGIC, FORMAT_VERSION, HEADER_SIZE, HeaderFlags, HEADER_FMT


@dataclass
class CNAHeader:
    version: int = FORMAT_VERSION
    flags: HeaderFlags = HeaderFlags(0)
    tensor_count: int = 0
    metadata_offset: int = 0
    codebook_offset: int = 0
    data_offset: int = 0
    compression_bitmap: int = 0
    header_checksum: int = 0

    def pack(self) -> bytes:
        buf = bytearray(HEADER_SIZE)
        HEADER_FMT.pack_into(
            buf,
            0,
            MAGIC,
            self.version,
            int(self.flags),
            self.tensor_count,
            self.metadata_offset,
            self.codebook_offset,
            self.data_offset,
            self.compression_bitmap,
            0,
        )
        checksum = _crc16(buf[:HEADER_SIZE - 2])
        struct.pack_into("<H", buf, HEADER_SIZE - 2, checksum)
        self.header_checksum = checksum
        return bytes(buf)

    @classmethod
    def unpack(cls, data: bytes) -> CNAHeader:
        if len(data) < HEADER_SIZE:
            raise ValueError(f"Header too short: {len(data)} < {HEADER_SIZE}")
        (
            magic,
            version,
            flags,
            tensor_count,
            metadata_offset,
            codebook_offset,
            data_offset,
            compression_bitmap,
            _reserved,
        ) = HEADER_FMT.unpack_from(data, 0)
        stored_checksum = struct.unpack_from("<H", data, HEADER_SIZE - 2)[0]
        if magic != MAGIC:
            raise ValueError(f"Invalid magic: {magic!r}, expected {MAGIC!r}")
        expected = _crc16(data[:HEADER_SIZE - 2])
        if stored_checksum != expected:
            raise ValueError(
                f"Header checksum mismatch: {stored_checksum} != {expected}"
            )
        return cls(
            version=version,
            flags=HeaderFlags(flags),
            tensor_count=tensor_count,
            metadata_offset=metadata_offset,
            codebook_offset=codebook_offset,
            data_offset=data_offset,
            compression_bitmap=compression_bitmap,
            header_checksum=stored_checksum,
        )


def _crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = (crc << 1) ^ 0x1021
            else:
                crc <<= 1
            crc &= 0xFFFF
    return crc
