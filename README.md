# CNA — Compact Neural Archive

CNA is a compact, flexible binary format for storing neural network weights.

It provides significantly smaller files than SafeTensors and GGUF while remaining simple, portable, and easy to integrate.

CNA is designed for:

* Model distribution
* Archival storage
* Quantized weight packing
* Compression research
* Future neural codecs and transform-based formats

---

## 🚀 Why CNA

Modern model formats generally fall into two categories:

* **SafeTensors** — safe and simple, but uncompressed
* **GGUF** — quantized, but not a general compression format

CNA fills the gap:

* 2–3× smaller than SafeTensors
* Multiple compression schemes
* Delta encoding between layers
* Codebook compression for low-bit weights
* Sparse RLE for near-zero tensors
* Mixed-precision quantization
* Memory-mapped reader
* Full benchmark suite included

From project benchmarks:

> CNA achieves 2.3× size reduction with only 25% longer load times.

> The random access penalty (3×) is the main trade-off, caused by per-tensor decompression overhead.

---

## 📦 Features

### Compression Schemes

| Scheme     | Description                                   |
| ---------- | --------------------------------------------- |
| ZSTD       | General-purpose entropy coding                |
| DELTA_ZSTD | Inter-layer structural deltas                 |
| SPARSE_RLE | Run-length encoding for highly sparse tensors |
| CODEBOOK   | K-means centroids + packed indices            |
| QUANTIZED  | Adaptive mixed-precision quantization         |

### Automatic Per-Tensor Selection

The writer automatically chooses the best compression strategy based on:

* Target bit-width
* Tensor sparsity
* Layer correlation
* Sensitivity scoring

### Fast Reader

* Memory-mapped I/O
* Lazy decompression
* Random access
* Sequential access
* CRC16 integrity verification

### Metadata System

* TLV-encoded architecture metadata
* Name table
* Codebook table
* Tensor index with xxHash names

### Converters

* SafeTensors → CNA
* CNA → SafeTensors
* GGUF → CNA (basic)

---

## 📊 Benchmarks

### Tiny Model (~43M Parameters)

| Metric             | CNA (3-bit avg) | SafeTensors | Result       |
| ------------------ | --------------- | ----------- | ------------ |
| File Size          | 75.3 MB         | 174.0 MB    | 2.3× smaller |
| Cold Load Time     | 316 ms          | 254 ms      | 1.2× slower  |
| Lazy Metadata Load | 0.8 ms          | 0.4 ms      | 2× slower    |
| Sequential Read    | 314 ms          | 172 ms      | 1.8× slower  |
| Random Access      | 13.5 ms         | 4.3 ms      | 3.1× slower  |

### Summary

CNA trades a modest load-time penalty for dramatically smaller model files.

---

## 🧠 When to Use CNA

### Use CNA When You Need

* Smaller model files
* Efficient archival storage
* Mixed-precision quantization
* Delta compression between layers
* Codebook-based low-bit packing
* A flexible container for compression research

### Use SafeTensors When You Need

* Maximum load speed
* Zero decompression overhead
* Broad ecosystem compatibility

### Use GGUF When You Need

* Direct quantized inference
* llama.cpp compatibility
* Runtime deployment over storage efficiency

---

## 📥 Installation

```bash
pip install -e .

pip install -e ".[convert]"

pip install -e ".[bench]"
```

---

## 🧪 Quick Start

### Write a CNA File

```python
import numpy as np

from cna.writer import CNABuilder
from cna.metadata import ModelMetadata

tensors = {
    "embed_tokens.weight": np.random.randn(32000, 512).astype(np.float16),
    "layers.0.q_proj.weight": np.random.randn(512, 512).astype(np.float16),
}

metadata = ModelMetadata(
    architecture="llama",
    vocab_size=32000,
    hidden_size=512,
    num_layers=1,
    num_heads=8,
)

builder = CNABuilder("model.cna")
builder.set_metadata(metadata)
builder.set_target_bits(3.0)
builder.add_tensors(tensors)
builder.build()
```

### Read a CNA File

```python
from cna.reader import CNAReader

with CNAReader("model.cna") as reader:
    print(reader.list_tensors())

    weights = reader.get_tensor(
        "layers.0.q_proj.weight"
    )
```

### Convert from SafeTensors

```python
from cna.converter.from_safetensors import from_safetensors

from_safetensors(
    model_dir="/path/to/hf/model",
    output_path="model.cna",
    target_bits=3.0,
)
```

---

## 🧱 Format Overview

A CNA file contains:

1. Fixed 64-byte header
2. Tensor index
3. Name table
4. Metadata section (TLV)
5. Optional codebook table
6. Compressed tensor blocks

See `format.py` for the complete binary specification.

---

## 🧪 Running Benchmarks

```bash
python benchmarks/run_benchmarks.py --models tiny --runs 2

python benchmarks/run_benchmarks.py --models tiny small medium --runs 5
```

---

## 📄 License

Released under the MIT License.

---

## 🤝 Contributing

Pull requests are welcome.

Areas where contributions are especially appreciated:

* New compression schemes
* Format optimizations
* Runtime integrations
* Model converters
* Benchmarking improvements

---

## 🌐 Roadmap

* [ ] Full GGUF → CNA converter
* [ ] CNA → GGUF quantized converter
* [ ] BLOCK_FP compression
* [ ] LUMEN transform-coding backend
* [ ] Progressive refinement
* [ ] Compressed-domain inference research

---

## ⭐ Summary

CNA is a compact, flexible, and practical alternative to SafeTensors and GGUF for storing neural network weights.

It is optimized for:

* Archival
* Distribution
* Compression research
* Future neural codec experimentation

The format combines aggressive compression with a simple implementation model and is designed to evolve alongside emerging neural storage techniques.
