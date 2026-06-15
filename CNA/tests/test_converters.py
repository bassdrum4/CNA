"""Tests for CNA converters."""
import tempfile
from pathlib import Path

import numpy as np
import pytest
from cna.metadata import ModelMetadata
from cna.writer import CNABuilder
from cna.reader import CNAReader
from cna.converter.to_safetensors import to_safetensors


def _has_safetensors():
    try:
        import safetensors
        return True
    except ImportError:
        return False


class TestCNAConverter:
    @pytest.mark.skipif(
        not _has_safetensors(), reason="safetensors not installed"
    )
    def test_to_safetensors_roundtrip(self):
        """Test CNA → SafeTensors conversion."""
        tensors = {
            "weight": np.random.randn(32, 32).astype(np.float32),
            "bias": np.random.randn(32).astype(np.float32),
        }
        metadata = ModelMetadata(
            architecture="llama",
            vocab_size=100,
            hidden_size=32,
            num_layers=2,
        )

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

            safetensors_dir = Path(tmpdir) / "safetensors_output"
            to_safetensors(cna_path, safetensors_dir)

            assert (safetensors_dir / "model.safetensors").exists()
            assert (safetensors_dir / "config.json").exists()

            try:
                from safetensors import safe_open
                with safe_open(safetensors_dir / "model.safetensors", framework="numpy") as f:
                    for name in tensors:
                        loaded = f.get_tensor(name)
                        np.testing.assert_array_almost_equal(loaded, tensors[name], decimal=2)
            except ImportError:
                pytest.skip("safetensors not installed")


class TestFromSafetensors:
    def test_import(self):
        from cna.converter.from_safetensors import from_safetensors
        assert callable(from_safetensors)
