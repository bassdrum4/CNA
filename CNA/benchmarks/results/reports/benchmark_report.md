# CNA Benchmark Report

## Executive Summary

### File Size Comparison

| Format | Model | Size (MB) | Reduction | Ratio |
|--------|-------|-----------|-----------|-------|
| cna | tiny | 75.26 | 13.5% | 1.16x |
| cna_zstd | tiny | 80.00 | 0.0% | 1.09x |
| safetensors | tiny | 174.02 | -100.0% | 0.50x |

### Compression Speed

| Format | Model | Compress (ms) | Decompress (ms) |
|--------|-------|---------------|-----------------|
| cna | tiny | 3099.7 | 334.7 |
| cna_codebook | tiny | 4921.1 | 0.0 |
| cna_sparse_rle | tiny | 5433.3 | 1270.1 |
| cna_zstd | tiny | 335.3 | 138.6 |
| safetensors | tiny | 1009.9 | 281.7 |

### Loading Time

| Format | Model | Cold Load (ms) | Lazy (ms) | Partial (ms) | Throughput (MB/s) |
|--------|-------|----------------|-----------|--------------|-------------------|
| cna | tiny | 315.6 | 0.8 | 206.3 | 238.4 |
| safetensors | tiny | 253.6 | 0.4 | 129.1 | 686.2 |

### Memory Usage

| Format | Model | Peak RSS (MB) | Baseline (MB) | Delta (MB) |
|--------|-------|---------------|---------------|------------|

### Streaming & Random Access

| Format | Model | Sequential (ms) | Throughput (MB/s) | Random Access (ms/tensor) |
|--------|-------|-----------------|-------------------|---------------------------|
| cna | tiny | 313.8 | 239.8 | 13.454 |
| safetensors | tiny | 172.2 | 1010.7 | 4.315 |

## Final Comparison

| Format | Size | Load Time | RAM Peak | Random Access | Overall Score |
|--------|------|-----------|----------|---------------|---------------|
| cna/tiny | 75.26 MB | 315.6 ms | 0.0 MB | 13.454 ms | 52.41 |
| cna_zstd/tiny | 80.00 MB | 0.0 ms | 0.0 MB | 0.000 ms | 51.08 |
| safetensors/tiny | 174.02 MB | 253.6 ms | 0.0 MB | 4.315 ms | 46.75 |

## Observations

- **tiny**: CNA achieves 2.31x size reduction vs Safetensors
- **tiny**: Fastest load is safetensors
