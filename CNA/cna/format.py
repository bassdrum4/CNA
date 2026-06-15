"""CNA format constants and enumerations."""
from enum import IntEnum, IntFlag
import struct

MAGIC = b"CNA\x01"
HEADER_SIZE = 64
TENSOR_INDEX_ENTRY_SIZE = 80
FORMAT_VERSION = 1


class Dtype(IntEnum):
    FP32 = 0
    FP16 = 1
    BF16 = 2
    INT8 = 3
    INT4 = 4
    INT2 = 5
    UINT8 = 6
    NF4 = 7
    FP8_E5M2 = 8
    FP8_E4M3 = 9


DTYPE_SIZES = {
    Dtype.FP32: 4,
    Dtype.FP16: 2,
    Dtype.BF16: 2,
    Dtype.INT8: 1,
    Dtype.INT4: 0.5,
    Dtype.INT2: 0.25,
    Dtype.UINT8: 1,
    Dtype.NF4: 0.5,
    Dtype.FP8_E5M2: 1,
    Dtype.FP8_E4M3: 1,
}


class CompressionScheme(IntEnum):
    NONE = 0
    ZSTD = 1
    DELTA_ZSTD = 2
    SPARSE_RLE = 3
    CODEBOOK = 4
    BLOCK_FP = 5


class HeaderFlags(IntFlag):
    HAS_METADATA = 1 << 0
    HAS_CODEBOOK = 1 << 1
    HAS_DELTA_ENCODING = 1 << 2
    HAS_SPARSE_ENCODING = 1 << 3
    HAS_BLOCK_FP = 1 << 4
    STREAMING_OK = 1 << 5


HEADER_FMT = struct.Struct("<4sHQQQQQBB16x")
# 9 pack values: magic(4s) + version(H) + flags(Q) + tensor_count(Q) +
# metadata_offset(Q) + codebook_offset(Q) + data_offset(Q) + compression_bitmap(B) +
# reserved(B) + padding(16x) = 4+2+8*5+1+1+16 = 64 bytes
# checksum is stored at offset 62 (HEADER_SIZE-2) and handled separately

TENSOR_ENTRY_FMT = struct.Struct("<Q32sBBBBHII8x")
# name_hash(Q) + name_hash_extra(32s) -> simplified: we use 8-byte hash
# Simplified tensor index entry:
# hash(8) + dtype(B) + ndim(B) + shape(16) + offset(Q) + compressed_size(I) +
# uncompressed_size(I) + scheme(B) + block_size(H) + checksum(I) + padding(8)
TENSOR_ENTRY_SIZE = 64

DELTA_BLOCK_HEADER_FMT = struct.Struct("<IHH")
# base_tensor_offset(I) + delta_count(H) + block_size(H)

SPARSE_RUN_HEADER_FMT = struct.Struct("<IH")
# run_length(I) + value(H - index into small values table)

CODEBOOK_HEADER_FMT = struct.Struct("<IH")
# num_centroids(H) + centroid_dtype(B) + padding(1) -> simplified
# num_entries(H) + entry_size(B) + padding(1)
