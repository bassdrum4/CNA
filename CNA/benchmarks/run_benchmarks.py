#!/usr/bin/env python3
"""Main benchmark orchestrator for CNA vs GGUF vs Safetensors comparison.

Usage:
    python benchmarks/run_benchmarks.py --models tiny --runs 2
    python benchmarks/run_benchmarks.py --models all --formats cna safetensors
    python benchmarks/run_benchmarks.py --models small medium --skip-gguf
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.compression_bench import benchmark_compression, benchmark_cna_schemes
from benchmarks.format_io import available_formats
from benchmarks.load_bench import benchmark_load
from benchmarks.memory_bench import benchmark_memory
from benchmarks.report import generate_charts, generate_markdown_report
from benchmarks.streaming_bench import benchmark_streaming
from benchmarks.utils import (
    MODEL_CONFIGS,
    BenchResult,
    ModelConfig,
    save_results_csv,
    save_results_json,
    warm_up,
    download_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="CNA Benchmark Suite")
    parser.add_argument(
        "--models", nargs="+", default=["tiny"],
        choices=list(MODEL_CONFIGS.keys()) + ["all"],
        help="Model sizes to benchmark",
    )
    parser.add_argument(
        "--formats", nargs="+", default=None,
        help="Formats to test (default: cna safetensors, plus gguf if installed)",
    )
    parser.add_argument("--runs", type=int, default=5, help="Number of runs per test")
    parser.add_argument("--cna-bits", type=float, default=3.0, help="CNA target bits avg")
    parser.add_argument("--output-dir", type=str, default="benchmarks/results", help="Output directory")
    parser.add_argument("--skip-gguf", action="store_true", help="Skip GGUF benchmarks")
    parser.add_argument("--skip-memory", action="store_true", help="Skip memory benchmarks")
    parser.add_argument("--skip-streaming", action="store_true", help="Skip streaming benchmarks")
    return parser.parse_args()


def main():
    args = parse_args()

    if "all" in args.models:
        model_names = list(MODEL_CONFIGS.keys())
    else:
        model_names = args.models

    if args.formats:
        formats = args.formats
    else:
        formats = available_formats(include_gguf=not args.skip_gguf)

    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "raw"
    reports_dir = output_dir / "reports"
    plots_dir = output_dir / "plots"
    raw_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CNA Benchmark Suite")
    print("=" * 80)
    print(f"Models:    {model_names}")
    print(f"Formats:   {formats}")
    print(f"Runs:      {args.runs}")
    print(f"CNA bits:  {args.cna_bits}")
    print(f"Output:    {output_dir}")
    print()

    all_results: list[BenchResult] = []
    start_time = time.time()

    for model_name in model_names:
        config = MODEL_CONFIGS[model_name]
        print(f"{'=' * 80}")
        print(f"Model: {config.name} (~{config.approx_params / 1e6:.0f}M params)")
        print(f"{'=' * 80}")

        model_path = download_model(model_name)
        
        warm_up()

        print("\n[1/4] Compression benchmark...")
        compress_results = benchmark_compression(config, model_path, formats, args.cna_bits, args.runs)
        all_results.extend(compress_results)
        _print_metric_summary(compress_results, ["compress_time_ms", "decompress_time_ms", "file_size_bytes"])

        print("\n  CNA per-scheme breakdown...")
        scheme_results = benchmark_cna_schemes(config, model_path, args.cna_bits, min(args.runs, 3))
        all_results.extend(scheme_results)
        _print_metric_summary(scheme_results, ["compress_time_ms", "decompress_time_ms"])

        print("\n[2/4] Load benchmark...")
        load_results = benchmark_load(config, model_path, formats, args.cna_bits, args.runs)
        all_results.extend(load_results)
        _print_metric_summary(load_results, ["cold_load_time_ms", "lazy_load_time_ms"])

        if not args.skip_streaming:
            print("\n[3/4] Streaming benchmark...")
            stream_results = benchmark_streaming(config, model_path, formats, args.cna_bits, args.runs)
            all_results.extend(stream_results)
            _print_metric_summary(stream_results, ["sequential_read_time_ms", "random_access_time_ms"])
        else:
            print("\n[3/4] Streaming benchmark... SKIPPED")

        if not args.skip_memory:
            print("\n[4/4] Memory benchmark...")
            mem_results = benchmark_memory(config, model_path, formats, args.cna_bits)
            all_results.extend(mem_results)
            _print_metric_summary(mem_results, ["peak_rss_mb", "rss_delta_mb"])
        else:
            print("\n[4/4] Memory benchmark... SKIPPED")

        print()

    elapsed = time.time() - start_time

    print("=" * 80)
    print("Saving results...")
    save_results_csv(all_results, raw_dir / "results.csv")
    save_results_json(all_results, raw_dir / "results.json")
    print(f"  Raw results: {raw_dir}")

    print("\nGenerating report...")
    report_path = generate_markdown_report(all_results, reports_dir / "benchmark_report.md")
    print(f"  Report: {report_path}")

    print("\nGenerating charts...")
    chart_files = generate_charts(all_results, plots_dir)
    for f in chart_files:
        print(f"  Chart: {f}")

    print(f"\nTotal time: {elapsed:.1f}s")
    print("=" * 80)

    _print_executive_summary(all_results, formats, model_names)

    return all_results


def _print_metric_summary(results: list[BenchResult], metrics: list[str]):
    for metric in metrics:
        matching = [r for r in results if r.metric == metric]
        if matching:
            parts = [f"{r.format}={r.value:.1f}{r.unit}" for r in matching]
            print(f"  {metric}: {', '.join(parts)}")


def _print_executive_summary(results: list[BenchResult], formats: list[str], models: list[str]):
    from benchmarks.utils import results_to_dict

    print("\n" + "=" * 80)
    print("EXECUTIVE SUMMARY")
    print("=" * 80)

    data = results_to_dict(results)

    for model in models:
        print(f"\n--- {model} ---")
        for fmt in formats:
            d = data.get(fmt, {}).get(model, {})
            size_mb = d.get("file_size_bytes", 0) / 1048576
            load_ms = d.get("cold_load_time_ms", 0)
            peak_ram = d.get("peak_rss_mb", 0)
            rand_ms = d.get("random_access_time_ms", 0)
            ratio = d.get("compression_ratio", 0)
            print(f"  {fmt}: {size_mb:.2f}MB | {ratio:.2f}x ratio | {load_ms:.1f}ms load | {peak_ram:.1f}MB RAM | {rand_ms:.3f}ms/rand")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
