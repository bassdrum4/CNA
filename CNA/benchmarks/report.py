"""Report generation: Markdown summary and matplotlib charts."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from .utils import BenchResult, results_to_dict


def generate_markdown_report(results: List[BenchResult], output_path: str | Path):
    """Generate a comprehensive Markdown benchmark report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = results_to_dict(results)
    models = sorted(set(r.model for r in results))
    formats = sorted(set(r.format for r in results))

    lines = []
    lines.append("# CNA Benchmark Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")

    # Size comparison
    lines.append("### File Size Comparison")
    lines.append("")
    lines.append("| Format | Model | Size (MB) | Reduction | Ratio |")
    lines.append("|--------|-------|-----------|-----------|-------|")
    for model in models:
        for fmt in formats:
            d = data.get(fmt, {}).get(model, {})
            size = d.get("file_size_bytes", 0)
            reduction = d.get("size_reduction_pct", 0)
            ratio = d.get("compression_ratio", 0)
            if size > 0:
                lines.append(f"| {fmt} | {model} | {size / 1048576:.2f} | {reduction:.1f}% | {ratio:.2f}x |")
    lines.append("")

    # Compression speed
    lines.append("### Compression Speed")
    lines.append("")
    lines.append("| Format | Model | Compress (ms) | Decompress (ms) |")
    lines.append("|--------|-------|---------------|-----------------|")
    for model in models:
        for fmt in formats:
            d = data.get(fmt, {}).get(model, {})
            ct = d.get("compress_time_ms", 0)
            dt = d.get("decompress_time_ms", 0)
            if ct > 0 or dt > 0:
                lines.append(f"| {fmt} | {model} | {ct:.1f} | {dt:.1f} |")
    lines.append("")

    # Load time
    lines.append("### Loading Time")
    lines.append("")
    lines.append("| Format | Model | Cold Load (ms) | Lazy (ms) | Partial (ms) | Throughput (MB/s) |")
    lines.append("|--------|-------|----------------|-----------|--------------|-------------------|")
    for model in models:
        for fmt in formats:
            d = data.get(fmt, {}).get(model, {})
            cold = d.get("cold_load_time_ms", 0)
            lazy = d.get("lazy_load_time_ms", 0)
            partial = d.get("partial_load_time_ms", 0)
            throughput = d.get("load_throughput_mbs", 0)
            if cold > 0:
                lines.append(f"| {fmt} | {model} | {cold:.1f} | {lazy:.1f} | {partial:.1f} | {throughput:.1f} |")
    lines.append("")

    # Memory usage
    lines.append("### Memory Usage")
    lines.append("")
    lines.append("| Format | Model | Peak RSS (MB) | Baseline (MB) | Delta (MB) |")
    lines.append("|--------|-------|---------------|---------------|------------|")
    for model in models:
        for fmt in formats:
            d = data.get(fmt, {}).get(model, {})
            peak = d.get("peak_rss_mb", 0)
            baseline = d.get("rss_baseline_mb", 0)
            delta = d.get("rss_delta_mb", 0)
            if peak > 0:
                lines.append(f"| {fmt} | {model} | {peak:.1f} | {baseline:.1f} | {delta:.1f} |")
    lines.append("")

    # Streaming
    lines.append("### Streaming & Random Access")
    lines.append("")
    lines.append("| Format | Model | Sequential (ms) | Throughput (MB/s) | Random Access (ms/tensor) |")
    lines.append("|--------|-------|-----------------|-------------------|---------------------------|")
    for model in models:
        for fmt in formats:
            d = data.get(fmt, {}).get(model, {})
            seq = d.get("sequential_read_time_ms", 0)
            tp = d.get("sequential_throughput_mbs", 0)
            rand = d.get("random_access_time_ms", 0)
            if seq > 0:
                lines.append(f"| {fmt} | {model} | {seq:.1f} | {tp:.1f} | {rand:.3f} |")
    lines.append("")

    # Overall comparison table
    lines.append("## Final Comparison")
    lines.append("")
    lines.append("| Format | Size | Load Time | RAM Peak | Random Access | Overall Score |")
    lines.append("|--------|------|-----------|----------|---------------|---------------|")
    for model in models:
        for fmt in formats:
            d = data.get(fmt, {}).get(model, {})
            size_mb = d.get("file_size_bytes", 0) / 1048576
            load = d.get("cold_load_time_ms", 0)
            ram = d.get("peak_rss_mb", 0)
            rand = d.get("random_access_time_ms", 0)
            score = _compute_overall_score(d)
            if size_mb > 0:
                lines.append(f"| {fmt}/{model} | {size_mb:.2f} MB | {load:.1f} ms | {ram:.1f} MB | {rand:.3f} ms | {score:.2f} |")
    lines.append("")

    # Observations
    lines.append("## Observations")
    lines.append("")
    lines.append(_generate_observations(data, formats, models))
    lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    return output_path


def _compute_overall_score(d: Dict[str, float]) -> float:
    """Compute a weighted overall efficiency score (0-100)."""
    score = 50.0

    ratio = d.get("compression_ratio", 1.0)
    score += min(25, (ratio - 1) * 10)

    load_ms = d.get("cold_load_time_ms", 1000)
    if load_ms > 0:
        score += max(0, min(15, 150 / load_ms))

    rand_ms = d.get("random_access_time_ms", 100)
    if rand_ms > 0:
        score += max(0, min(10, 5 / rand_ms))

    return min(100, max(0, score))


def _generate_observations(data: Dict, formats: List[str], models: List[str]) -> str:
    lines = []

    if len(formats) >= 2:
        cna_data = data.get("cna", {})
        st_data = data.get("safetensors", {})
        if cna_data and st_data:
            for model in models:
                cna_size = cna_data.get(model, {}).get("file_size_bytes", 0)
                st_size = st_data.get(model, {}).get("file_size_bytes", 0)
                if cna_size > 0 and st_size > 0:
                    ratio = st_size / cna_size
                    lines.append(f"- **{model}**: CNA achieves {ratio:.2f}x size reduction vs Safetensors")

    for model in models:
        model_data = {fmt: data.get(fmt, {}).get(model, {}) for fmt in formats}
        fastest = min(formats, key=lambda f: model_data[f].get("cold_load_time_ms", float("inf")))
        lines.append(f"- **{model}**: Fastest load is {fastest}")

    if not lines:
        lines.append("- Insufficient data for observations")

    return "\n".join(lines)


def generate_charts(results: List[BenchResult], output_dir: str | Path):
    """Generate benchmark charts as PNG files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping chart generation")
        return []

    data = results_to_dict(results)
    models = sorted(set(r.model for r in results))
    formats = sorted(set(r.format for r in results))
    chart_files = []

    # 1. File size comparison
    chart_files.append(_chart_file_size(data, models, formats, output_dir))

    # 2. Load time comparison
    chart_files.append(_chart_load_time(data, models, formats, output_dir))

    # 3. Compression speed
    chart_files.append(_chart_compression_speed(data, models, formats, output_dir))

    # 4. RAM usage
    chart_files.append(_chart_ram_usage(data, models, formats, output_dir))

    # 5. Random access latency
    chart_files.append(_chart_random_access(data, models, formats, output_dir))

    # 6. Size vs speed tradeoff
    chart_files.append(_chart_tradeoff(data, models, formats, output_dir))

    return [f for f in chart_files if f is not None]


def _chart_file_size(data, models, formats, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(models))
    width = 0.8 / len(formats)

    for i, fmt in enumerate(formats):
        sizes = [data.get(fmt, {}).get(m, {}).get("file_size_bytes", 0) / 1048576 for m in models]
        ax.bar([xi + i * width for xi in x], sizes, width, label=fmt)

    ax.set_xlabel("Model")
    ax.set_ylabel("File Size (MB)")
    ax.set_title("File Size Comparison")
    ax.set_xticks([xi + width * (len(formats) - 1) / 2 for xi in x])
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    path = output_dir / "file_size_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_load_time(data, models, formats, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(models))
    width = 0.8 / len(formats)

    for i, fmt in enumerate(formats):
        times = [data.get(fmt, {}).get(m, {}).get("cold_load_time_ms", 0) for m in models]
        ax.bar([xi + i * width for xi in x], times, width, label=fmt)

    ax.set_xlabel("Model")
    ax.set_ylabel("Load Time (ms)")
    ax.set_title("Cold Load Time Comparison")
    ax.set_xticks([xi + width * (len(formats) - 1) / 2 for xi in x])
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    path = output_dir / "load_time_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_compression_speed(data, models, formats, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax_idx, metric in enumerate(["compress_time_ms", "decompress_time_ms"]):
        ax = axes[ax_idx]
        x = range(len(models))
        width = 0.8 / len(formats)

        for i, fmt in enumerate(formats):
            vals = [data.get(fmt, {}).get(m, {}).get(metric, 0) for m in models]
            ax.bar([xi + i * width for xi in x], vals, width, label=fmt)

        label = "Compression" if metric == "compress_time_ms" else "Decompression"
        ax.set_xlabel("Model")
        ax.set_ylabel(f"{label} Time (ms)")
        ax.set_title(f"{label} Speed")
        ax.set_xticks([xi + width * (len(formats) - 1) / 2 for xi in x])
        ax.set_xticklabels(models)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    path = output_dir / "compression_speed.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_ram_usage(data, models, formats, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(models))
    width = 0.8 / len(formats)

    for i, fmt in enumerate(formats):
        rams = [data.get(fmt, {}).get(m, {}).get("peak_rss_mb", 0) for m in models]
        ax.bar([xi + i * width for xi in x], rams, width, label=fmt)

    ax.set_xlabel("Model")
    ax.set_ylabel("Peak RSS (MB)")
    ax.set_title("Peak Memory Usage During Load")
    ax.set_xticks([xi + width * (len(formats) - 1) / 2 for xi in x])
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    path = output_dir / "ram_usage.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_random_access(data, models, formats, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(models))
    width = 0.8 / len(formats)

    for i, fmt in enumerate(formats):
        times = [data.get(fmt, {}).get(m, {}).get("random_access_time_ms", 0) for m in models]
        ax.bar([xi + i * width for xi in x], times, width, label=fmt)

    ax.set_xlabel("Model")
    ax.set_ylabel("Random Access Latency (ms/tensor)")
    ax.set_title("Random Tensor Access Latency")
    ax.set_xticks([xi + width * (len(formats) - 1) / 2 for xi in x])
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    path = output_dir / "random_access_latency.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _chart_tradeoff(data, models, formats, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63"]

    for i, fmt in enumerate(formats):
        for j, model in enumerate(models):
            d = data.get(fmt, {}).get(model, {})
            size = d.get("file_size_bytes", 0) / 1048576
            speed = d.get("cold_load_time_ms", 0)
            if size > 0 and speed > 0:
                ax.scatter(size, speed, s=200, c=colors[i % len(colors)], label=f"{fmt}/{model}" if j == 0 else "", alpha=0.8)
                ax.annotate(f"{fmt[0].upper()}-{model[0].upper()}", (size, speed), textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax.set_xlabel("File Size (MB)")
    ax.set_ylabel("Load Time (ms)")
    ax.set_title("Size vs Speed Tradeoff")
    ax.legend()
    ax.grid(alpha=0.3)

    path = output_dir / "size_vs_speed_tradeoff.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
