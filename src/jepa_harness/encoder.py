"""Observation encoders for the hybrid JEPA harness.

Design notes (see odd/tasks/jepa-hybrid-harness.md S3):

- State and action encoders are separate instances; Agentic-JEPA showed that a
  shared encoder collapses state and action representations into one mode.
- The real ``Gemma4Encoder`` requires a CUDA machine (RTX 3090) and imports
  ``transformers`` lazily, so everything in this module is importable on a
  CPU-only dev machine.
- ``MockEncoder`` is a deterministic stand-in used by the whole test suite.
"""

from __future__ import annotations

import hashlib
from typing import Protocol, Union

import torch
from PIL import Image

Observation = Union[str, Image.Image]


class Encoder(Protocol):
    """Embeds an observation (text or image) into a single unit-norm vector."""

    dim: int

    def encode(self, obs: Observation) -> torch.Tensor: ...

    def encode_text(self, text: str) -> torch.Tensor: ...

    def encode_image(self, image: Image.Image) -> torch.Tensor: ...


def _seeded_vector(seed_text: str, dim: int) -> torch.Tensor:
    """Deterministic unit-norm vector derived from a seed string."""
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    generator = torch.Generator().manual_seed(seed)
    vector = torch.randn(dim, generator=generator, dtype=torch.float32)
    return vector / vector.norm()


class MockEncoder:
    """Deterministic hash-based encoder. Stable across runs and platforms."""

    def __init__(self, dim: int = 2560, salt: str = "state") -> None:
        self.dim = dim
        self._salt = salt

    def encode(self, obs: Observation) -> torch.Tensor:
        if isinstance(obs, str):
            return self.encode_text(obs)
        if isinstance(obs, Image.Image):
            return self.encode_image(obs)
        raise TypeError(
            f"Unsupported observation type {type(obs).__name__}; "
            "expected str or PIL.Image.Image"
        )

    def encode_text(self, text: str) -> torch.Tensor:
        return _seeded_vector(f"{self._salt}:text:{text}", self.dim)

    def encode_image(self, image: Image.Image) -> torch.Tensor:
        return _seeded_vector(f"{self._salt}:image:{image.tobytes()!r}", self.dim)


class Gemma4Encoder:
    """Multimodal encoder backed by Gemma 4 (E4B by default).

    Produces a last-token pooled hidden state of the instruction-tuned model
    for a text prompt or an image+prompt pair, normalized to unit length.
    Requires CUDA (RTX 3090); imports transformers lazily.
    """

    def __init__(
        self,
        model_id: str = "google/gemma-4-E4B-it",
        device: str = "cuda",
        dtype: str = "auto",
        load_in_8bit: bool = True,
    ) -> None:
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:  # pragma: no cover - exercised on GPU machine only
            raise RuntimeError(
                "Gemma4Encoder requires the 'transformers' package; "
                "install with: pip install transformers>=5.10.1"
            ) from exc

        self.model_id = model_id
        kwargs = {"device_map": device, "dtype": dtype}
        if load_in_8bit:
            kwargs["load_in_8bit"] = True
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        self._model.eval()
        self.dim = self._model.config.text_config.hidden_size

    @torch.no_grad()
    def encode(self, obs: Observation) -> torch.Tensor:
        if isinstance(obs, str):
            return self.encode_text(obs)
        if isinstance(obs, Image.Image):
            return self.encode_image(obs)
        raise TypeError(
            f"Unsupported observation type {type(obs).__name__}; "
            "expected str or PIL.Image.Image"
        )

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self._processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": text}]}],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)
        hidden = self._model.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )[0]
        return self._pool(hidden, inputs["input_ids"])

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        inputs = self._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Describe this image."},
                    ],
                }
            ],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)
        outputs = self._model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            pixel_values=inputs.get("pixel_values"),
        )
        hidden = outputs.hidden_states[-1][0]
        return self._pool(hidden, inputs["input_ids"])

    def _pool(self, hidden: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Last-token pooling, then unit normalization."""
        emb = hidden[0, -1, :].float()
        return emb / emb.norm()
