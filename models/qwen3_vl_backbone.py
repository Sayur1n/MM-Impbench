"""Frozen Qwen3-VL feature adapter for the MM-ImpScore backbone ablation.

Qwen3-VL is a unified causal VLM, not a BLIP-style ITC/ITM retrieval model.
This adapter therefore exposes *analogous*, explicitly named features through
the historical ``BackboneOutput`` interface:

``e_T``
    Last attended token from a text-only language-model pass.
``e_I``
    Mean of the vision-merger output tokens (already in the LLM hidden space).
``m_text`` / ``m_image``
    Native text-only / image-only hidden states used by strict modality
    ablations so the removed modality cannot leak through the joint stream.
``m``
    Last attended token from an image+text pass, optionally at an intermediate
    decoder layer.  Qwen3-VL has no CLS token.

All Qwen parameters, including its native vision merger, remain frozen.  Only
the existing MM-ImpScore projections/heads outside this adapter are trained.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn as nn

from .backbone import BackboneOutput

logger = logging.getLogger(__name__)


class Qwen3VLProcessorAdapter:
    """Expose the small processor surface expected by ``ImplicitDataset``."""

    is_qwen3_vl = True

    def __init__(self, processor: Any):
        self.raw_processor = processor
        self.tokenizer = processor.tokenizer
        self.image_processor = processor.image_processor

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.raw_processor(*args, **kwargs)

    def prepare_multimodal_sample(self, image: Any, text: str) -> dict[str, torch.Tensor]:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": text},
            ],
        }]
        encoded = self.raw_processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            # Qwen3-VL only emits mm_token_type_ids when explicitly requested
            # (default False in 4.57.x), so ask for it rather than re-deriving
            # the image/text type map by hand.
            return_mm_token_type_ids=True,
        )
        # Qwen3-VL >= 4.57 returns mm_token_type_ids.  Keep one compatibility
        # alias for early processor builds which called it token_type_ids.
        mm_types = encoded.get("mm_token_type_ids", encoded.get("token_type_ids"))
        if mm_types is None:
            raise RuntimeError(
                "Qwen3-VL processor did not return mm_token_type_ids; "
                "install transformers>=4.57.0."
            )
        return {
            "pixel_values": encoded["pixel_values"],
            "image_grid_thw": encoded["image_grid_thw"],
            "joint_input_ids": encoded["input_ids"],
            "joint_attention_mask": encoded["attention_mask"],
            "mm_token_type_ids": mm_types,
        }


class Qwen3VLEmbeddingProcessorAdapter(Qwen3VLProcessorAdapter):
    """Official-style text/image/joint inputs for Qwen3-VL-Embedding."""

    is_qwen3_vl_embedding = True

    def __init__(
        self,
        processor: Any,
        instruction: str = "Represent the user's input.",
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ):
        super().__init__(processor)
        self.instruction = instruction
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        # The official embedder uses right padding and last-attended pooling.
        self.tokenizer.padding_side = "right"

    def _conversation(self, text: str | None, image: Any | None) -> list[dict]:
        content = []
        if image is not None:
            image_item = {"type": "image", "image": image}
            if self.min_pixels is not None:
                image_item["min_pixels"] = int(self.min_pixels)
            if self.max_pixels is not None:
                image_item["max_pixels"] = int(self.max_pixels)
            content.append(image_item)
        if text is not None:
            content.append({"type": "text", "text": text})
        if not content:
            content.append({"type": "text", "text": "NULL"})
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.instruction}],
            },
            {"role": "user", "content": content},
        ]

    def _encode(self, text: str | None, image: Any | None) -> dict[str, torch.Tensor]:
        encoded = self.raw_processor.apply_chat_template(
            self._conversation(text, image),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        mm_types = encoded.get("mm_token_type_ids", encoded.get("token_type_ids"))
        if image is not None and mm_types is None:
            raise RuntimeError(
                "Qwen3-VL-Embedding processor did not return mm_token_type_ids"
            )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "mm_token_type_ids": mm_types,
            "pixel_values": encoded.get("pixel_values"),
            "image_grid_thw": encoded.get("image_grid_thw"),
        }

    def prepare_text_sample(self, text: str) -> dict[str, torch.Tensor]:
        return self._encode(text=text, image=None)

    def prepare_multimodal_sample(self, image: Any, text: str) -> dict[str, torch.Tensor]:
        joint = self._encode(text=text, image=image)
        image_only = self._encode(text=None, image=image)
        if (
            joint["image_grid_thw"].shape != image_only["image_grid_thw"].shape
            or not torch.equal(joint["image_grid_thw"], image_only["image_grid_thw"])
        ):
            raise RuntimeError("Joint and image-only Qwen grids do not match")
        return {
            "pixel_values": joint["pixel_values"],
            "image_grid_thw": joint["image_grid_thw"],
            "joint_input_ids": joint["input_ids"],
            "joint_attention_mask": joint["attention_mask"],
            "mm_token_type_ids": joint["mm_token_type_ids"],
            "image_only_input_ids": image_only["input_ids"],
            "image_only_attention_mask": image_only["attention_mask"],
            "image_only_mm_token_type_ids": image_only["mm_token_type_ids"],
        }


class Qwen3VLBackbone(nn.Module):
    """Frozen Qwen3-VL adapter implementing the MM-ImpScore backbone contract."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        freeze: bool = True,
        pooling: str = "last",
        joint_layer: int = -1,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        forward_chunk_size: int = 1,
        local_files_only: bool = True,
    ):
        super().__init__()
        if not freeze:
            raise ValueError(
                "The Qwen3-VL ablation intentionally supports only a frozen VLM backbone."
            )
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "Qwen3-VL requires transformers>=4.57.0; install requirements-vlm.txt"
            ) from exc

        self.model_name = model_name
        self.freeze = True
        self.pooling = pooling
        if self.pooling != "last":
            raise ValueError(
                "Qwen3-VL causal features currently require pooling='last'; "
                "CLS pooling is not defined."
            )
        self.joint_layer = int(joint_layer)
        self.forward_chunk_size = int(forward_chunk_size)
        if self.forward_chunk_size < 1:
            raise ValueError("forward_chunk_size must be >= 1")
        torch_dtype = self._resolve_dtype(dtype)
        self.local_files_only = bool(local_files_only)
        self.vlm = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            local_files_only=self.local_files_only,
        )
        self.processor = Qwen3VLProcessorAdapter(
            AutoProcessor.from_pretrained(
                model_name, local_files_only=self.local_files_only
            )
        )
        self.qformer_tokenizer = self.processor.tokenizer

        text_cfg = self.vlm.config.text_config
        vision_cfg = self.vlm.config.vision_config
        self.qformer_dim = int(text_cfg.hidden_size)
        self.itc_dim = self.qformer_dim
        self.vision_dim = int(vision_cfg.hidden_size)
        vision_out_dim = int(getattr(vision_cfg, "out_hidden_size", self.itc_dim))
        if vision_out_dim != self.itc_dim:
            raise ValueError(
                "Qwen vision merger output must equal the LLM hidden size for this "
                f"ablation, got {vision_out_dim} and {self.itc_dim}."
            )
        self._freeze()

    @staticmethod
    def _resolve_dtype(name: str) -> torch.dtype:
        normalized = str(name).lower()
        choices = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if normalized not in choices:
            raise ValueError(f"Unsupported Qwen dtype: {name!r}")
        return choices[normalized]

    def _freeze(self) -> None:
        for parameter in self.vlm.parameters():
            parameter.requires_grad = False
        self.vlm.eval()

    def freeze_backbone(self) -> None:
        self._freeze()
        self.freeze = True

    def unfreeze_backbone(self) -> None:
        raise RuntimeError("Qwen3-VL unfreezing is outside this ablation's scope")

    def train(self, mode: bool = True) -> "Qwen3VLBackbone":
        super().train(mode)
        self.vlm.eval()
        return self

    @staticmethod
    def _last_attended(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
        index = positions.masked_fill(~mask.bool(), -1).max(dim=1).values.clamp_min(0)
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), index]

    def _select_joint_hidden(self, outputs: Any) -> torch.Tensor:
        if self.joint_layer == -1:
            return outputs.last_hidden_state
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Qwen3-VL did not return decoder hidden states")
        # HF hidden_states[0] is the embedding output; decoder layer k is k+1.
        layer = self.joint_layer
        if layer >= 0:
            layer += 1
        try:
            return hidden_states[layer]
        except IndexError as exc:
            raise ValueError(
                f"joint_layer={self.joint_layer} is outside the available decoder layers"
            ) from exc

    def _encode_text_raw(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.vlm.model.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return self._last_attended(outputs.last_hidden_state, attention_mask)

    @torch.no_grad()
    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # Cast at the boundary for the same reason as forward(): the frozen VLM
        # emits bfloat16 while the trainable heads and z_p stay float32.
        return nn.functional.normalize(
            self._encode_text_raw(input_ids, attention_mask).float(), dim=-1
        ).detach()

    def make_null_text_inputs(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del attention_mask
        pad_id = self.qformer_tokenizer.pad_token_id or 0
        eos_id = self.qformer_tokenizer.eos_token_id or pad_id
        null_ids = torch.full_like(input_ids, int(pad_id))
        null_mask = torch.zeros_like(input_ids)
        null_ids[:, 0] = int(eos_id)
        null_mask[:, 0] = 1
        return null_ids, null_mask

    def forward(
        self,
        pixel_values: torch.Tensor,
        qformer_input_ids: torch.Tensor,
        qformer_attention_mask: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        joint_input_ids: Optional[torch.Tensor] = None,
        joint_attention_mask: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        debug: bool = False,
    ) -> BackboneOutput:
        required = {
            "image_grid_thw": image_grid_thw,
            "joint_input_ids": joint_input_ids,
            "joint_attention_mask": joint_attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"Qwen3-VL batch is missing: {', '.join(missing)}")

        # A family-aware physical batch can contain dozens of samples. Since
        # the VLM is frozen, extract its features in small no-grad chunks and
        # concatenate them before the trainable MM-ImpScore heads run.
        raw_patch_counts = image_grid_thw.prod(dim=-1).tolist()
        pixel_chunks = list(torch.split(pixel_values, raw_patch_counts, dim=0))
        text_parts = []
        image_parts = []
        joint_parts = []
        with torch.no_grad():
            batch_size = qformer_input_ids.shape[0]
            for start in range(0, batch_size, self.forward_chunk_size):
                stop = min(start + self.forward_chunk_size, batch_size)
                chunk_pixels = torch.cat(pixel_chunks[start:stop], dim=0)
                chunk_grid = image_grid_thw[start:stop]
                text_parts.append(self._encode_text_raw(
                    qformer_input_ids[start:stop],
                    qformer_attention_mask[start:stop],
                ))
                image_outputs = self.vlm.get_image_features(
                    pixel_values=chunk_pixels,
                    image_grid_thw=chunk_grid,
                    return_dict=True,
                )
                image_parts.append(torch.stack([
                    tokens.mean(dim=0) for tokens in image_outputs.pooler_output
                ]))
                joint_outputs = self.vlm.model(
                    input_ids=joint_input_ids[start:stop],
                    attention_mask=joint_attention_mask[start:stop],
                    pixel_values=chunk_pixels,
                    image_grid_thw=chunk_grid,
                    mm_token_type_ids=mm_token_type_ids[start:stop],
                    use_cache=False,
                    output_hidden_states=self.joint_layer != -1,
                    return_dict=True,
                )
                joint_hidden = self._select_joint_hidden(joint_outputs)
                joint_parts.append(self._last_attended(
                    joint_hidden, joint_attention_mask[start:stop]
                ))
        text_raw = torch.cat(text_parts, dim=0)
        image_raw = torch.cat(image_parts, dim=0)
        joint_raw = torch.cat(joint_parts, dim=0)

        e_T = nn.functional.normalize(text_raw, dim=-1)
        e_I = nn.functional.normalize(image_raw, dim=-1)
        if debug:
            logger.info(
                "[Qwen3VL] e_T=%s e_I=%s m=%s layer=%d",
                tuple(e_T.shape), tuple(e_I.shape), tuple(joint_raw.shape),
                self.joint_layer,
            )
        # The frozen VLM runs in its own low-precision dtype (bfloat16), while
        # the trainable heads stay float32. Cast at the boundary so the heads
        # see float32 exactly like the BLIP-2 path, instead of promoting the
        # whole trainable stack to bfloat16.
        return BackboneOutput(
            e_I=e_I.float(),
            e_T=e_T.float(),
            m_image=image_raw.float(),
            m=joint_raw.float(),
            v=image_raw.float(),
            m_text=text_raw.float(),
        )

    def get_dimensions(self) -> dict[str, int]:
        return {
            "vision_dim": self.vision_dim,
            "qformer_dim": self.qformer_dim,
            "itc_dim": self.itc_dim,
        }


class Qwen3VLEmbeddingBackbone(Qwen3VLBackbone):
    """Qwen3-VL-Embedding adapter using aligned final-EOS representations.

    ``e_T`` and ``e_I`` are produced by complete text-only and image-only
    forward passes through the embedding checkpoint. ``m`` is the equivalent
    mixed image+text representation. This follows the dual-tower checkpoint's
    training semantics; it does not substitute a raw ViT pooled feature.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-Embedding-8B",
        freeze: bool = True,
        pooling: str = "last",
        joint_layer: int = -1,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        forward_chunk_size: int = 1,
        instruction: str = "Represent the user's input.",
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        local_files_only: bool = True,
    ):
        super().__init__(
            model_name=model_name,
            freeze=freeze,
            pooling=pooling,
            joint_layer=joint_layer,
            dtype=dtype,
            attn_implementation=attn_implementation,
            forward_chunk_size=forward_chunk_size,
            local_files_only=local_files_only,
        )
        self.processor = Qwen3VLEmbeddingProcessorAdapter(
            self.processor.raw_processor,
            instruction=instruction,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        self.qformer_tokenizer = self.processor.tokenizer

    def _encode_text_raw(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        # Use the complete Qwen3VLModel path, matching the official embedding
        # wrapper even though this particular input has no visual tokens.
        outputs = self.vlm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return self._last_attended(outputs.last_hidden_state, attention_mask)

    def forward(
        self,
        pixel_values: torch.Tensor,
        qformer_input_ids: torch.Tensor,
        qformer_attention_mask: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
        joint_input_ids: Optional[torch.Tensor] = None,
        joint_attention_mask: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        image_only_input_ids: Optional[torch.Tensor] = None,
        image_only_attention_mask: Optional[torch.Tensor] = None,
        image_only_mm_token_type_ids: Optional[torch.Tensor] = None,
        debug: bool = False,
    ) -> BackboneOutput:
        required = {
            "image_grid_thw": image_grid_thw,
            "joint_input_ids": joint_input_ids,
            "joint_attention_mask": joint_attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "image_only_input_ids": image_only_input_ids,
            "image_only_attention_mask": image_only_attention_mask,
            "image_only_mm_token_type_ids": image_only_mm_token_type_ids,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(
                f"Qwen3-VL-Embedding batch is missing: {', '.join(missing)}"
            )

        raw_patch_counts = image_grid_thw.prod(dim=-1).tolist()
        pixel_chunks = list(torch.split(pixel_values, raw_patch_counts, dim=0))
        text_parts = []
        image_parts = []
        joint_parts = []
        with torch.no_grad():
            batch_size = qformer_input_ids.shape[0]
            for start in range(0, batch_size, self.forward_chunk_size):
                stop = min(start + self.forward_chunk_size, batch_size)
                chunk_pixels = torch.cat(pixel_chunks[start:stop], dim=0)
                chunk_grid = image_grid_thw[start:stop]

                text_parts.append(self._encode_text_raw(
                    qformer_input_ids[start:stop],
                    qformer_attention_mask[start:stop],
                ))

                image_outputs = self.vlm.model(
                    input_ids=image_only_input_ids[start:stop],
                    attention_mask=image_only_attention_mask[start:stop],
                    pixel_values=chunk_pixels,
                    image_grid_thw=chunk_grid,
                    mm_token_type_ids=image_only_mm_token_type_ids[start:stop],
                    use_cache=False,
                    return_dict=True,
                )
                image_parts.append(self._last_attended(
                    image_outputs.last_hidden_state,
                    image_only_attention_mask[start:stop],
                ))

                joint_outputs = self.vlm.model(
                    input_ids=joint_input_ids[start:stop],
                    attention_mask=joint_attention_mask[start:stop],
                    pixel_values=chunk_pixels,
                    image_grid_thw=chunk_grid,
                    mm_token_type_ids=mm_token_type_ids[start:stop],
                    use_cache=False,
                    output_hidden_states=self.joint_layer != -1,
                    return_dict=True,
                )
                joint_hidden = self._select_joint_hidden(joint_outputs)
                joint_parts.append(self._last_attended(
                    joint_hidden, joint_attention_mask[start:stop]
                ))

        text_raw = torch.cat(text_parts, dim=0)
        image_raw = torch.cat(image_parts, dim=0)
        joint_raw = torch.cat(joint_parts, dim=0)
        e_T = nn.functional.normalize(text_raw, dim=-1)
        e_I = nn.functional.normalize(image_raw, dim=-1)
        if debug:
            logger.info(
                "[Qwen3VLEmbedding] e_T=%s e_I=%s m=%s layer=%d",
                tuple(e_T.shape), tuple(e_I.shape), tuple(joint_raw.shape),
                self.joint_layer,
            )
        # The frozen VLM runs in its own low-precision dtype (bfloat16), while
        # the trainable heads stay float32. Cast at the boundary so the heads
        # see float32 exactly like the BLIP-2 path, instead of promoting the
        # whole trainable stack to bfloat16.
        return BackboneOutput(
            e_I=e_I.float(),
            e_T=e_T.float(),
            m_image=image_raw.float(),
            m=joint_raw.float(),
            v=image_raw.float(),
            m_text=text_raw.float(),
        )
