"""Single-sample model inputs for every supported backbone.

The batched training/evaluation path builds inputs through ``ImplicitDataset``
(per-sample encoding) and ``Collator`` (padding/concatenation). The scoring
utilities in ``tests/hate_detection_implicitness`` run one sample at a time and
historically hard-coded the BLIP-2 encoding, which silently produced wrong
inputs -- or crashed -- on a unified-VLM backbone.

``encode_model_inputs`` reproduces the dataset's per-sample encoding and then
applies the batch-of-one shape rules of the collator, so a frozen backbone sees
exactly what it was trained with:

* ``pixel_values`` stays unbatched for a VLM (variable patch counts are
  concatenated along dim 0) and keeps its leading batch dim for BLIP-2.
* every sequence/grid field gains a leading batch dim.
"""

from __future__ import annotations

from typing import Any

import torch

# Fields a unified-VLM backbone additionally consumes. Kept in one place so the
# scoring utilities and ``evaluate.py::_optional_vlm_inputs`` cannot drift.
VLM_INPUT_FIELDS = (
    "image_grid_thw",
    "joint_input_ids",
    "joint_attention_mask",
    "mm_token_type_ids",
    "image_only_input_ids",
    "image_only_attention_mask",
    "image_only_mm_token_type_ids",
)


def is_unified_vlm(processor: Any) -> bool:
    """True for chat-templated VLM processors (Qwen3-VL family)."""
    return bool(getattr(processor, "is_qwen3_vl", False))


def encode_model_inputs(
    processor: Any,
    qformer_tokenizer: Any,
    image: Any,
    text: str,
    max_text_length: int = 128,
) -> dict[str, torch.Tensor]:
    """Model kwargs for one (image, text) pair, shaped as a batch of one.

    Args:
        processor: ``model.backbone.processor``
        qformer_tokenizer: ``model.backbone.qformer_tokenizer``; unused for
            VLM backbones, which encode text through the chat template.
        image: PIL image
        text: the model-facing text
        max_text_length: BLIP-2 padding length (ignored by VLM backbones)

    Returns:
        Keyword arguments for ``ImplicitnessScoreModel.forward`` on CPU.
    """
    if is_unified_vlm(processor):
        image_encoding = processor.prepare_multimodal_sample(image, text)
        text_encoding = processor.prepare_text_sample(text)
        inputs = {
            # The backbone splits raw patches out of dim 0, so this one field
            # deliberately drops the batch dim the processor added.
            "pixel_values": image_encoding["pixel_values"].squeeze(0),
            "qformer_input_ids": text_encoding["input_ids"],
            "qformer_attention_mask": text_encoding["attention_mask"],
        }
        inputs.update({
            name: image_encoding[name]
            for name in VLM_INPUT_FIELDS
            if name in image_encoding
        })
        return inputs

    image_encoding = processor(images=image, return_tensors="pt")
    text_encoding = qformer_tokenizer(
        text,
        padding="max_length",
        max_length=max_text_length,
        truncation=True,
        return_tensors="pt",
    )
    return {
        "pixel_values": image_encoding["pixel_values"],
        "qformer_input_ids": text_encoding["input_ids"],
        "qformer_attention_mask": text_encoding["attention_mask"],
    }


def move_to_device(
    inputs: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    """Move every input tensor to ``device``."""
    return {name: value.to(device) for name, value in inputs.items()}
