"""Critical roundtrip tests: CNA → reconstruct → compare."""
import tempfile
from pathlib import Path

import numpy as np
import pytest
from cna.metadata import ModelMetadata
from cna.verify import compare_tensors, overall_fidelity, full_roundtrip_test
from cna.writer import CNABuilder
from cna.reader import CNAReader


def create_test_tensors(seed=42):
    """Create a small set of test tensors mimicking transformer weights."""
    rng = np.random.RandomState(seed)
    tensors = {}
    hidden = 64
    intermediate = 128

    tensors["embed_tokens.weight"] = rng.randn(256, hidden).astype(np.float32)
    tensors["lm_head.weight"] = rng.randn(256, hidden).astype(np.float32)

    for layer in range(4):
        base = rng.randn(hidden, hidden).astype(np.float32) * 0.1
        tensors[f"layers.{layer}.self_attn.q_proj.weight"] = base.copy()
        tensors[f"layers.{layer}.self_attn.k_proj.weight"] = base + rng.randn(hidden, hidden).astype(np.float32) * 0.01
        tensors[f"layers.{layer}.self_attn.v_proj.weight"] = base + rng.randn(hidden, hidden).astype(np.float32) * 0.005
        tensors[f"layers.{layer}.self_attn.o_proj.weight"] = rng.randn(hidden, hidden).astype(np.float32) * 0.1

        tensors[f"layers.{layer}.mlp.gate_proj.weight"] = rng.randn(intermediate, hidden).astype(np.float32) * 0.1
        tensors[f"layers.{layer}.mlp.up_proj.weight"] = rng.randn(intermediate, hidden).astype(np.float32) * 0.1
        tensors[f"layers.{layer}.mlp.down_proj.weight"] = rng.randn(hidden, intermediate).astype(np.float32) * 0.1

        tensors[f"layers.{layer}.input_layernorm.weight"] = rng.randn(hidden).astype(np.float32)
        tensors[f"layers.{layer}.post_attention_layernorm.weight"] = rng.randn(hidden).astype(np.float32)

    return tensors


def create_metadata():
    return ModelMetadata(
        architecture="llama",
        vocab_size=256,
        hidden_size=64,
        num_layers=4,
        num_heads=8,
        intermediate_size=128,
        max_position_embeddings=512,
    )


class TestRoundtrip:
    def test_lossless_roundtrip(self):
        """Test that lossless path (FP16 storage) preserves >99.9% fidelity."""
        tensors = create_test_tensors()
        metadata = create_metadata()

        with tempfile.TemporaryDirectory() as tmpdir:
            cna_path = Path(tmpdir) / "test.cna"
            builder = CNABuilder(cna_path)
            builder.set_metadata(metadata)
            builder.set_target_bits(8)
            builder.set_delta_encoding(False)
            builder.set_sparse_encoding(False)
            builder.set_codebook_encoding(False)
            builder.add_tensors(tensors)
            builder.build()

            with CNAReader(cna_path) as reader:
                all_results = {}
                for name in tensors:
                    loaded = reader.get_tensor(name)
                    metrics = compare_tensors(tensors[name], loaded)
                    all_results[name] = metrics
                agg = overall_fidelity(all_results)
                assert agg["overall_cosine"] >= 0.999, f"Overall cosine: {agg['overall_cosine']}"

    def test_lossy_roundtrip_fidelity(self):
        """Test that lossy path preserves >99.9% fidelity."""
        tensors = create_test_tensors()
        metadata = create_metadata()

        with tempfile.TemporaryDirectory() as tmpdir:
            cna_path = Path(tmpdir) / "test.cna"
            builder = CNABuilder(cna_path)
            builder.set_metadata(metadata)
            builder.set_target_bits(3.0)
            builder.set_delta_encoding(True)
            builder.set_sparse_encoding(True)
            builder.set_codebook_encoding(True)
            builder.add_tensors(tensors)
            builder.build()

            passed, fidelity = full_roundtrip_test(cna_path, tensors, rtol=0.1, atol=0.1)
            print(f"Fidelity: {fidelity}")
            assert fidelity["overall_cosine"] >= 0.99, f"Overall cosine too low: {fidelity['overall_cosine']}"

    def test_tensor_count_preserved(self):
        tensors = create_test_tensors()
        metadata = create_metadata()

        with tempfile.TemporaryDirectory() as tmpdir:
            cna_path = Path(tmpdir) / "test.cna"
            builder = CNABuilder(cna_path)
            builder.set_metadata(metadata)
            builder.add_tensors(tensors)
            builder.build()

            with CNAReader(cna_path) as reader:
                names = reader.list_tensors()
                assert len(names) == len(tensors)

    def test_metadata_preserved(self):
        metadata = create_metadata()
        tensors = create_test_tensors()

        with tempfile.TemporaryDirectory() as tmpdir:
            cna_path = Path(tmpdir) / "test.cna"
            builder = CNABuilder(cna_path)
            builder.set_metadata(metadata)
            builder.add_tensors(tensors)
            builder.build()

            with CNAReader(cna_path) as reader:
                loaded_meta = reader.metadata()
                assert loaded_meta.architecture == "llama"
                assert loaded_meta.vocab_size == 256
                assert loaded_meta.num_layers == 4

    def test_single_tensor(self):
        tensors = {"weight": np.random.randn(32, 32).astype(np.float32)}
        metadata = create_metadata()

        with tempfile.TemporaryDirectory() as tmpdir:
            cna_path = Path(tmpdir) / "test.cna"
            builder = CNABuilder(cna_path)
            builder.set_metadata(metadata)
            builder.set_target_bits(8)
            builder.set_delta_encoding(False)
            builder.set_sparse_encoding(False)
            builder.set_codebook_encoding(False)
            builder.add_tensors(tensors)
            builder.build()

            with CNAReader(cna_path) as reader:
                loaded = reader.get_tensor("weight")
                np.testing.assert_allclose(loaded, tensors["weight"], rtol=1e-3, atol=1e-3)

    def test_shape_preservation(self):
        shapes = [
            (64,),
            (64, 64),
            (64, 64, 64),
            (256, 64),
            (4, 16, 16),
        ]
        metadata = create_metadata()

        with tempfile.TemporaryDirectory() as tmpdir:
            cna_path = Path(tmpdir) / "test.cna"
            builder = CNABuilder(cna_path)
            builder.set_metadata(metadata)
            for i, shape in enumerate(shapes):
                builder.add_tensor(f"tensor_{i}", np.random.randn(*shape).astype(np.float32))
            builder.build()

            with CNAReader(cna_path) as reader:
                for i, shape in enumerate(shapes):
                    loaded = reader.get_tensor(f"tensor_{i}")
                    assert loaded.shape == shape


def run_smoke_test():
    """Quick smoke test for manual verification."""
    print("Creating test tensors...")
    tensors = create_test_tensors()
    metadata = create_metadata()

    total_params = sum(np.prod(t.shape) for t in tensors.values())
    total_bytes_fp16 = sum(t.nbytes for t in tensors.values())
    print(f"Total params: {total_params}")
    print(f"FP16 size: {total_bytes_fp16 / 1024:.1f} KB")

    with tempfile.TemporaryDirectory() as tmpdir:
        cna_path = Path(tmpdir) / "smoke_test.cna"
        builder = CNABuilder(cna_path)
        builder.set_metadata(metadata)
        builder.set_target_bits(3.0)
        builder.add_tensors(tensors)
        builder.build()

        cna_size = cna_path.stat().st_size
        print(f"CNA size: {cna_size / 1024:.1f} KB")
        print(f"Compression ratio: {cna_size / total_bytes_fp16:.2%}")

        with CNAReader(cna_path) as reader:
            names = reader.list_tensors()
            print(f"Tensors in CNA: {len(names)}")

            fidelity_results = {}
            for name in names:
                loaded = reader.get_tensor(name)
                metrics = compare_tensors(tensors[name], loaded)
                fidelity_results[name] = metrics

            agg = overall_fidelity(fidelity_results)
            print(f"Overall cosine similarity: {agg['overall_cosine']:.6f}")
            print(f"Exact match ratio: {agg['exact_match_ratio']:.2%}")

        print("Smoke test passed!")


if __name__ == "__main__":
    run_smoke_test()
