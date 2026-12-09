"""Tests for the encoder module.

All tests run on CPU with the deterministic MockEncoder: the real Gemma 4
encoder lives behind the same interface but is only exercised on the RTX 3090
machine (S2).
"""

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture
def mock_encoder():
    from jepa_harness.encoder import MockEncoder

    return MockEncoder(dim=64)


class TestEncoderContract:
    def test_encode_text_returns_normalized_vector(self, mock_encoder):
        emb = mock_encoder.encode_text("the agent picked up the key")
        assert isinstance(emb, torch.Tensor)
        assert emb.shape == (64,)
        assert emb.dtype == torch.float32
        assert torch.isfinite(emb).all()
        assert abs(emb.norm().item() - 1.0) < 1e-5

    def test_encode_image_returns_normalized_vector(self, mock_encoder):
        img = Image.new("RGB", (32, 32), color=(10, 20, 30))
        emb = mock_encoder.encode_image(img)
        assert emb.shape == (64,)
        assert emb.dtype == torch.float32
        assert abs(emb.norm().item() - 1.0) < 1e-5

    def test_encode_dispatches_text_and_image(self, mock_encoder):
        img = Image.new("RGB", (8, 8))
        assert torch.allclose(
            mock_encoder.encode("hello"), mock_encoder.encode_text("hello")
        )
        assert torch.allclose(mock_encoder.encode(img), mock_encoder.encode_image(img))

    def test_unsupported_observation_raises(self, mock_encoder):
        with pytest.raises(TypeError):
            mock_encoder.encode(12345)


class TestMockEncoderDeterminism:
    def test_same_text_same_embedding(self, mock_encoder):
        a = mock_encoder.encode_text("room has a door and a key")
        b = mock_encoder.encode_text("room has a door and a key")
        assert torch.equal(a, b)

    def test_different_text_different_embedding(self, mock_encoder):
        a = mock_encoder.encode_text("empty room")
        b = mock_encoder.encode_text("crowded room")
        assert not torch.allclose(a, b, atol=1e-3)

    def test_same_image_same_embedding(self, mock_encoder):
        img1 = Image.new("RGB", (16, 16), color=(1, 2, 3))
        img2 = Image.new("RGB", (16, 16), color=(1, 2, 3))
        assert torch.equal(mock_encoder.encode_image(img1), mock_encoder.encode_image(img2))

    def test_different_image_different_embedding(self, mock_encoder):
        img1 = Image.new("RGB", (16, 16), color=(255, 0, 0))
        img2 = Image.new("RGB", (16, 16), color=(0, 0, 255))
        assert not torch.allclose(
            mock_encoder.encode_image(img1), mock_encoder.encode_image(img2), atol=1e-3
        )


class TestStateActionSeparation:
    """S3: state and action encoders must be separate to avoid representation
    collapse (Agentic-JEPA finding)."""

    def test_separate_encoders_give_independent_embeddings(self, mock_encoder):
        from jepa_harness.encoder import MockEncoder

        action_encoder = MockEncoder(dim=64, salt="action")
        state = mock_encoder.encode_text("go north")
        action = action_encoder.encode_text("go north")
        assert not torch.allclose(state, action, atol=1e-3)
