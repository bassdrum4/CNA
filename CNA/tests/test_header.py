"""Tests for CNA header read/write."""
import pytest
from cna.header import CNAHeader, _crc16
from cna.format import HEADER_SIZE, MAGIC, HeaderFlags


class TestCNAHeader:
    def test_pack_unpack_roundtrip(self):
        header = CNAHeader(
            version=1,
            flags=HeaderFlags.HAS_METADATA | HeaderFlags.STREAMING_OK,
            tensor_count=42,
            metadata_offset=1024,
            codebook_offset=2048,
            data_offset=4096,
            compression_bitmap=0x0F,
        )
        packed = header.pack()
        assert len(packed) == HEADER_SIZE

        restored = CNAHeader.unpack(packed)
        assert restored.version == 1
        assert restored.flags == HeaderFlags.HAS_METADATA | HeaderFlags.STREAMING_OK
        assert restored.tensor_count == 42
        assert restored.metadata_offset == 1024
        assert restored.codebook_offset == 2048
        assert restored.data_offset == 4096
        assert restored.compression_bitmap == 0x0F

    def test_invalid_magic(self):
        bad_data = b"BAD\x01" + b"\x00" * (HEADER_SIZE - 4)
        with pytest.raises(ValueError, match="Invalid magic"):
            CNAHeader.unpack(bad_data)

    def test_checksum_corruption(self):
        header = CNAHeader()
        packed = bytearray(header.pack())
        packed[HEADER_SIZE - 3] ^= 0xFF
        with pytest.raises(ValueError, match="checksum mismatch"):
            CNAHeader.unpack(bytes(packed))

    def test_header_too_short(self):
        with pytest.raises(ValueError, match="too short"):
            CNAHeader.unpack(b"\x00" * 10)

    def test_default_values(self):
        header = CNAHeader()
        packed = header.pack()
        restored = CNAHeader.unpack(packed)
        assert restored.version == 1
        assert restored.tensor_count == 0
        assert restored.flags == HeaderFlags(0)

    def test_all_flags(self):
        all_flags = HeaderFlags(0x3F)
        header = CNAHeader(flags=all_flags)
        packed = header.pack()
        restored = CNAHeader.unpack(packed)
        assert restored.flags == all_flags
