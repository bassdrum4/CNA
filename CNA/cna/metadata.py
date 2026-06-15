"""Binary TLV metadata encoding for model info."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

# TLV tag definitions
TAG_ARCHITECTURE = 0x01
TAG_VOCAB_SIZE = 0x02
TAG_HIDDEN_SIZE = 0x03
TAG_NUM_LAYERS = 0x04
TAG_NUM_HEADS = 0x05
TAG_INTERMEDIATE_SIZE = 0x06
TAG_MAX_POSITION_EMBEDDINGS = 0x07
TAG_TOKENIZER_HASH = 0x08
TAG_ROPE_BASE = 0x09
TAG_DTYPE = 0x0A
TAG_ATTENTION_BIAS = 0x0B
TAG_TIE_WORD_EMBEDDINGS = 0x0C
TAG_CUSTOM = 0xFE
TAG_END = 0xFF

# TLV header: tag(B) + length(H) = 3 bytes per entry
TLV_HEADER_FMT = struct.Struct("<BH")

# Architecture IDs
ARCH_UNKNOWN = 0
ARCH_LLAMA = 1
ARCH_GPT2 = 2
ARCH_GPT_NEOX = 3
ARCH_MISTRAL = 4
ARCH_QWEN = 5
ARCH_GEMMA = 6
ARCH_phi3 = 7
ARCH_BERT = 8

ARCH_NAMES = {
    ARCH_LLAMA: "llama",
    ARCH_GPT2: "gpt2",
    ARCH_GPT_NEOX: "gpt_neox",
    ARCH_MISTRAL: "mistral",
    ARCH_QWEN: "qwen",
    ARCH_GEMMA: "gemma",
    ARCH_phi3: "phi3",
    ARCH_BERT: "bert",
}

NAME_TO_ARCH = {v: k for k, v in ARCH_NAMES.items()}


@dataclass
class ModelMetadata:
    architecture: str = "unknown"
    vocab_size: int = 0
    hidden_size: int = 0
    num_layers: int = 0
    num_heads: int = 0
    intermediate_size: int = 0
    max_position_embeddings: int = 0
    tokenizer_hash: bytes = b""
    rope_base: float = 10000.0
    dtype: str = "fp16"
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    custom: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture": self.architecture,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "intermediate_size": self.intermediate_size,
            "max_position_embeddings": self.max_position_embeddings,
            "tokenizer_hash": self.tokenizer_hash.hex() if self.tokenizer_hash else "",
            "rope_base": self.rope_base,
            "dtype": self.dtype,
            "attention_bias": self.attention_bias,
            "tie_word_embeddings": self.tie_word_embeddings,
            "custom": self.custom,
        }

    def pack(self) -> bytes:
        parts = []
        arch_id = NAME_TO_ARCH.get(self.architecture, ARCH_UNKNOWN)
        parts.append(_tlv_pack(TAG_ARCHITECTURE, struct.pack("<B", arch_id)))
        parts.append(_tlv_pack(TAG_VOCAB_SIZE, struct.pack("<Q", self.vocab_size)))
        parts.append(_tlv_pack(TAG_HIDDEN_SIZE, struct.pack("<I", self.hidden_size)))
        parts.append(_tlv_pack(TAG_NUM_LAYERS, struct.pack("<H", self.num_layers)))
        parts.append(_tlv_pack(TAG_NUM_HEADS, struct.pack("<H", self.num_heads)))
        parts.append(
            _tlv_pack(
                TAG_INTERMEDIATE_SIZE, struct.pack("<I", self.intermediate_size)
            )
        )
        parts.append(
            _tlv_pack(
                TAG_MAX_POSITION_EMBEDDINGS,
                struct.pack("<I", self.max_position_embeddings),
            )
        )
        if self.tokenizer_hash:
            parts.append(_tlv_pack(TAG_TOKENIZER_HASH, self.tokenizer_hash[:32]))
        parts.append(
            _tlv_pack(TAG_ROPE_BASE, struct.pack("<f", self.rope_base))
        )
        dtype_id = _dtype_name_to_id(self.dtype)
        parts.append(_tlv_pack(TAG_DTYPE, struct.pack("<B", dtype_id)))
        parts.append(
            _tlv_pack(TAG_ATTENTION_BIAS, struct.pack("<B", int(self.attention_bias)))
        )
        parts.append(
            _tlv_pack(
                TAG_TIE_WORD_EMBEDDINGS,
                struct.pack("<B", int(self.tie_word_embeddings)),
            )
        )
        for key, value in self.custom.items():
            key_bytes = key.encode("utf-8")
            val_bytes = _pack_value(value)
            parts.append(
                _tlv_pack(TAG_CUSTOM, struct.pack("<H", len(key_bytes)) + key_bytes + val_bytes)
            )
        parts.append(bytes([TAG_END]))
        return b"".join(parts)

    @classmethod
    def unpack(cls, data: bytes) -> ModelMetadata:
        meta = cls()
        pos = 0
        while pos < len(data):
            if pos + 3 > len(data):
                break
            tag = data[pos]
            pos += 1
            if tag == TAG_END:
                break
            length = struct.unpack_from("<H", data, pos)[0]
            pos += 2
            value = data[pos : pos + length]
            pos += length
            if tag == TAG_ARCHITECTURE:
                arch_id = struct.unpack_from("<B", value, 0)[0]
                meta.architecture = ARCH_NAMES.get(arch_id, "unknown")
            elif tag == TAG_VOCAB_SIZE:
                meta.vocab_size = struct.unpack_from("<Q", value, 0)[0]
            elif tag == TAG_HIDDEN_SIZE:
                meta.hidden_size = struct.unpack_from("<I", value, 0)[0]
            elif tag == TAG_NUM_LAYERS:
                meta.num_layers = struct.unpack_from("<H", value, 0)[0]
            elif tag == TAG_NUM_HEADS:
                meta.num_heads = struct.unpack_from("<H", value, 0)[0]
            elif tag == TAG_INTERMEDIATE_SIZE:
                meta.intermediate_size = struct.unpack_from("<I", value, 0)[0]
            elif tag == TAG_MAX_POSITION_EMBEDDINGS:
                meta.max_position_embeddings = struct.unpack_from("<I", value, 0)[0]
            elif tag == TAG_TOKENIZER_HASH:
                meta.tokenizer_hash = value
            elif tag == TAG_ROPE_BASE:
                meta.rope_base = struct.unpack_from("<f", value, 0)[0]
            elif tag == TAG_DTYPE:
                dtype_id = struct.unpack_from("<B", value, 0)[0]
                meta.dtype = _id_to_dtype_name(dtype_id)
            elif tag == TAG_ATTENTION_BIAS:
                meta.attention_bias = bool(struct.unpack_from("<B", value, 0)[0])
            elif tag == TAG_TIE_WORD_EMBEDDINGS:
                meta.tie_word_embeddings = bool(struct.unpack_from("<B", value, 0)[0])
            elif tag == TAG_CUSTOM:
                key_len = struct.unpack_from("<H", value, 0)[0]
                key = value[2 : 2 + key_len].decode("utf-8")
                val = _unpack_value(value[2 + key_len :])
                meta.custom[key] = val
        return meta


def _tlv_pack(tag: int, value: bytes) -> bytes:
    return bytes([tag]) + struct.pack("<H", len(value)) + value


def _dtype_name_to_id(name: str) -> int:
    mapping = {
        "fp32": 0,
        "fp16": 1,
        "bf16": 2,
        "int8": 3,
        "int4": 4,
        "int2": 5,
        "uint8": 6,
        "nf4": 7,
    }
    return mapping.get(name, 1)


def _id_to_dtype_name(id: int) -> str:
    mapping = {0: "fp32", 1: "fp16", 2: "bf16", 3: "int8", 4: "int4", 5: "int2", 6: "uint8", 7: "nf4"}
    return mapping.get(id, "fp16")


def _pack_value(value: Any) -> bytes:
    if isinstance(value, bool):
        return struct.pack("<B?", 0x01, value)
    elif isinstance(value, int):
        return struct.pack("<Bi", 0x02, value)
    elif isinstance(value, float):
        return struct.pack("<Bf", 0x03, value)
    elif isinstance(value, str):
        b = value.encode("utf-8")
        return struct.pack("<BH", 0x04, len(b)) + b
    else:
        return struct.pack("<B", 0x00)


def _unpack_value(data: bytes) -> Any:
    if len(data) < 1:
        return None
    type_id = data[0]
    if type_id == 0x01 and len(data) >= 2:
        return struct.unpack_from("<B", data, 1)[0] != 0
    elif type_id == 0x02 and len(data) >= 5:
        return struct.unpack_from("<i", data, 1)[0]
    elif type_id == 0x03 and len(data) >= 5:
        return struct.unpack_from("<f", data, 1)[0]
    elif type_id == 0x04 and len(data) >= 3:
        slen = struct.unpack_from("<H", data, 1)[0]
        return data[3 : 3 + slen].decode("utf-8")
    return None
