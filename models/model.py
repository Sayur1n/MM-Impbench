"""Main ImplicitnessScoreModel orchestrating all components.

Forward returns dict with:
  - s_imp: learnable implicitness score [B]
  - s_cos: cosine implicitness score [B]
  - z_c: compositional representation [B, z_dim]
  - z_p: pragmatic representation [B, z_dim]
  - e_I: ITC-aligned image embedding [B, D_proj]
  - e_T: ITC-aligned text embedding [B, D_proj]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn

from .backbone import BLIP2Backbone, BackboneOutput
from .qwen3_vl_backbone import Qwen3VLBackbone, Qwen3VLEmbeddingBackbone
from .compositional import (
    CompositionalBranch,
    JointCompositionalBranch,
    SingleModalityCompositionalBranch,
)
from .pragmatic import PragmaticBranch
from .scoring import ImplicitnessScorer

logger = logging.getLogger(__name__)

PRAGMATIC_MODES = {
    "contrastive",
    "contrastive_image_residual",
    "mixed_supervision",
    "teacher_alignment",
    "teacher_alignment_relative",
}

COMPOSITIONAL_INPUT_MODES = {
    "itc_fusion",
    "itm_joint",
    "text_only",
    "image_only",
}


@dataclass
class ModelOutput:
    """Container for model forward outputs."""

    s_imp: torch.Tensor    # [B] learnable implicitness score
    s_cos: torch.Tensor    # [B] cosine implicitness score
    z_c: torch.Tensor      # [B, z_dim] compositional representation
    z_p: torch.Tensor      # [B, z_dim] pragmatic representation
    e_I: torch.Tensor      # [B, D_proj] ITC-aligned image embedding
    e_T: torch.Tensor      # [B, D_proj] ITC-aligned text embedding
    z_p_image: Optional[torch.Tensor] = None  # [B, z_dim], relative mode only
    modality_weights: Optional[torch.Tensor] = None  # [B, 2], [text, image]


class ImplicitnessScoreModel(nn.Module):
    """Multimodal Implicitness Score model.

    Architecture:
        BLIP-2 (ITC-aligned) → (e_I, e_T, m)
            ├── Compositional Branch: (e_I, e_T) → z_c [itc_fusion]
            │                         or m → z_c [itm_joint]
            │                         or e_T/e_I → z_c [text_only/image_only]
            ├── Pragmatic Branch: m → z_p
            │                      or native m_text/m_image → z_p [Qwen single-modality]
            └── Scorer: (z_c, z_p) → s_imp, s_cos

    In BLIP-2 single-modality modes, the missing modality is replaced by a
    fixed null input before computing ``m``. Qwen instead uses its native
    text-only/image-only hidden state for z_p because its joint token stream is
    separate from qformer_input_ids. Neither route exposes sample information
    from the removed modality to z_c or z_p.

    Uses BLIP-2's pre-trained ITC projections for aligned image/text embeddings.
    """

    def __init__(
        self,
        backbone: BLIP2Backbone | Qwen3VLBackbone | Qwen3VLEmbeddingBackbone,
        compositional: nn.Module,
        pragmatic: PragmaticBranch,
        scorer: ImplicitnessScorer,
        pragmatic_mode: str = "contrastive",
        compositional_input_mode: str = "itc_fusion",
    ):
        super().__init__()
        self.backbone = backbone
        self.compositional = compositional
        self.pragmatic = pragmatic
        self.scorer = scorer
        if compositional_input_mode not in COMPOSITIONAL_INPUT_MODES:
            raise ValueError(
                f"Unknown compositional input mode {compositional_input_mode!r}; "
                f"expected one of {sorted(COMPOSITIONAL_INPUT_MODES)}"
            )
        if compositional_input_mode == "itc_fusion" and not isinstance(
            compositional, CompositionalBranch
        ):
            raise TypeError("itc_fusion requires CompositionalBranch")
        if compositional_input_mode == "itm_joint" and not isinstance(
            compositional, JointCompositionalBranch
        ):
            raise TypeError("itm_joint requires JointCompositionalBranch")
        if compositional_input_mode in {"text_only", "image_only"} and not isinstance(
            compositional, SingleModalityCompositionalBranch
        ):
            raise TypeError(
                f"{compositional_input_mode} requires "
                "SingleModalityCompositionalBranch"
            )
        self.compositional_input_mode = compositional_input_mode
        if pragmatic_mode not in PRAGMATIC_MODES:
            raise ValueError(
                f"Unknown pragmatic mode {pragmatic_mode!r}; expected one of "
                f"{sorted(PRAGMATIC_MODES)}"
            )
        self.pragmatic_mode = pragmatic_mode
        # Keep the frozen teacher in its native ITC space.  When z_dim differs,
        # a trainable student-side head makes z_dim a genuine tunable parameter
        # without allowing the detached teacher target itself to drift.
        self.teacher_alignment_projection = (
            nn.Identity()
            if not self.requires_teacher or backbone.itc_dim == pragmatic.z_dim
            else nn.Linear(pragmatic.z_dim, backbone.itc_dim, bias=False)
        )

    @classmethod
    def from_config(cls, cfg: Any) -> "ImplicitnessScoreModel":
        """Build model from Hydra config.

        Args:
            cfg: Hydra config with backbone, model sections

        Returns:
            ImplicitnessScoreModel instance
        """
        backbone_kind = str(cfg.backbone.get("kind", "blip2_retrieval"))
        if backbone_kind == "blip2_retrieval":
            backbone = BLIP2Backbone(
                model_name=cfg.backbone.model_name,
                freeze=cfg.backbone.freeze,
                pooling=cfg.model.pooling,
            )
        elif backbone_kind == "qwen3_vl":
            qwen_cfg = cfg.backbone.get("qwen3_vl", {}) or {}
            backbone = Qwen3VLBackbone(
                model_name=cfg.backbone.model_name,
                freeze=cfg.backbone.freeze,
                pooling=str(qwen_cfg.get("text_pooling", "last")),
                joint_layer=int(qwen_cfg.get("joint_layer", -1)),
                dtype=str(qwen_cfg.get("dtype", "bfloat16")),
                attn_implementation=str(
                    qwen_cfg.get("attn_implementation", "sdpa")
                ),
                forward_chunk_size=int(qwen_cfg.get("forward_chunk_size", 1)),
                local_files_only=bool(qwen_cfg.get("local_files_only", True)),
            )
        elif backbone_kind == "qwen3_vl_embedding":
            qwen_cfg = cfg.backbone.get("qwen3_vl", {}) or {}
            backbone = Qwen3VLEmbeddingBackbone(
                model_name=cfg.backbone.model_name,
                freeze=cfg.backbone.freeze,
                pooling=str(qwen_cfg.get("text_pooling", "last")),
                joint_layer=int(qwen_cfg.get("joint_layer", -1)),
                dtype=str(qwen_cfg.get("dtype", "bfloat16")),
                attn_implementation=str(
                    qwen_cfg.get("attn_implementation", "sdpa")
                ),
                forward_chunk_size=int(qwen_cfg.get("forward_chunk_size", 1)),
                instruction=str(
                    qwen_cfg.get("instruction", "Represent the user's input.")
                ),
                min_pixels=qwen_cfg.get("min_pixels"),
                max_pixels=qwen_cfg.get("max_pixels"),
                local_files_only=bool(qwen_cfg.get("local_files_only", True)),
            )
        else:
            raise ValueError(
                f"Unknown backbone.kind={backbone_kind!r}; expected "
                "'blip2_retrieval', 'qwen3_vl', or 'qwen3_vl_embedding'"
            )
        dims = backbone.get_dimensions()

        compositional_input_mode = cfg.model.compositional.get(
            "input_mode", "itc_fusion"
        )
        gate_cfg = cfg.model.compositional.get("modality_gate", {}) or {}
        gate_enabled = bool(gate_cfg.get("enabled", False))
        if gate_enabled and compositional_input_mode != "itc_fusion":
            raise ValueError(
                "Pure-ITC modality gating requires "
                "model.compositional.input_mode=itc_fusion"
            )
        if compositional_input_mode == "itc_fusion":
            compositional = CompositionalBranch(
                itc_dim=dims["itc_dim"],
                z_dim=cfg.model.z_dim,
                dropout=cfg.model.compositional.dropout,
                fusion_mode=cfg.model.compositional.get("fusion_mode", "cat"),
                projection_mode=cfg.model.compositional.get("projection_mode", "linear"),
                modality_gate_enabled=gate_enabled,
                modality_gate_mode=str(gate_cfg.get("mode", "softmax")),
                modality_gate_input_source=str(
                    gate_cfg.get("input_source", "projected")
                ),
                modality_gate_hidden_dim=int(gate_cfg.get("hidden_dim", 256)),
                modality_gate_dropout=float(gate_cfg.get("dropout", 0.1)),
                modality_gate_temperature=float(gate_cfg.get("temperature", 1.0)),
                modality_gate_min_weight=float(gate_cfg.get("min_weight", 0.1)),
                modality_gate_residual_scale=float(
                    gate_cfg.get("residual_scale", 0.1)
                ),
            )
        elif compositional_input_mode == "itm_joint":
            compositional = JointCompositionalBranch(
                qformer_dim=dims["qformer_dim"],
                z_dim=cfg.model.z_dim,
                dropout=cfg.model.compositional.dropout,
                projection_mode=cfg.model.compositional.get("projection_mode", "linear"),
            )
        elif compositional_input_mode in {"text_only", "image_only"}:
            compositional = SingleModalityCompositionalBranch(
                itc_dim=dims["itc_dim"],
                z_dim=cfg.model.z_dim,
                dropout=cfg.model.compositional.dropout,
                projection_mode=cfg.model.compositional.get("projection_mode", "linear"),
            )
        else:
            raise ValueError(
                f"Unknown compositional input mode {compositional_input_mode!r}; "
                f"expected one of {sorted(COMPOSITIONAL_INPUT_MODES)}"
            )

        # Build pragmatic branch
        pragmatic = PragmaticBranch(
            qformer_dim=dims["qformer_dim"],
            z_dim=cfg.model.z_dim,
            dropout=cfg.model.pragmatic.dropout,
            projection_mode=cfg.model.pragmatic.get("projection_mode", "linear"),
        )

        # Build scorer
        scorer = ImplicitnessScorer(
            z_dim=cfg.model.z_dim,
            hidden_dim=cfg.model.scorer.hidden_dim,
            num_layers=cfg.model.scorer.num_layers,
            dropout=cfg.model.scorer.dropout,
            score_mode=cfg.model.get("score_mode", "learnable"),
            fusion_mode=cfg.model.scorer.get("fusion_mode", "cat"),
            alignment_mode=cfg.model.scorer.get("alignment_mode", "learned"),
        )

        return cls(
            backbone=backbone,
            compositional=compositional,
            pragmatic=pragmatic,
            scorer=scorer,
            pragmatic_mode=cfg.model.pragmatic.get("mode", "contrastive"),
            compositional_input_mode=compositional_input_mode,
        )

    @property
    def requires_teacher(self) -> bool:
        return self.pragmatic_mode in {
            "mixed_supervision",
            "teacher_alignment",
            "teacher_alignment_relative",
        }

    def encode_pragmatic_teacher(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the family's semantic anchor into a frozen teacher target.

        The teacher is text-only and receives no gradient even when the
        backbone is configured as trainable.
        """
        if not self.requires_teacher:
            raise RuntimeError(
                f"Pragmatic mode {self.pragmatic_mode!r} does not use a teacher"
            )
        with torch.no_grad():
            return self.backbone.encode_text(input_ids, attention_mask).detach()

    def project_pragmatic_for_teacher(self, z_p: torch.Tensor) -> torch.Tensor:
        """Map a student pragmatic vector into the frozen teacher ITC space."""
        return self.teacher_alignment_projection(z_p)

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
    ) -> ModelOutput:
        """
        Args:
            pixel_values: [B, C, H, W] image tensor
            qformer_input_ids: [B, N_t] text token ids (BERT tokenizer)
            qformer_attention_mask: [B, N_t] text attention mask
            debug: if True, print shape information

        Returns:
            ModelOutput with s_imp, s_cos, z_c, z_p, e_I, e_T
        """
        # Modality-information ablation keeps the pretrained joint Q-Former
        # path shape-compatible while replacing the removed modality with one
        # sample-independent null input.  This is an information ablation, not
        # a FLOP/parameter pruning experiment.
        backbone_pixel_values = pixel_values
        backbone_input_ids = qformer_input_ids
        backbone_attention_mask = qformer_attention_mask
        if self.compositional_input_mode == "text_only":
            backbone_pixel_values = torch.zeros_like(pixel_values)
        elif self.compositional_input_mode == "image_only":
            backbone_input_ids, backbone_attention_mask = (
                self.backbone.make_null_text_inputs(
                    qformer_input_ids,
                    qformer_attention_mask,
                )
            )

        # Extract backbone representations. In ablation modes, m is more
        # precisely a null-modality joint representation rather than a genuine
        # two-modality ITM representation.
        extra_backbone_inputs = {}
        if isinstance(self.backbone, Qwen3VLBackbone):
            extra_backbone_inputs = {
                "image_grid_thw": image_grid_thw,
                "joint_input_ids": joint_input_ids,
                "joint_attention_mask": joint_attention_mask,
                "mm_token_type_ids": mm_token_type_ids,
            }
            if isinstance(self.backbone, Qwen3VLEmbeddingBackbone):
                extra_backbone_inputs.update({
                    "image_only_input_ids": image_only_input_ids,
                    "image_only_attention_mask": image_only_attention_mask,
                    "image_only_mm_token_type_ids": image_only_mm_token_type_ids,
                })
        backbone_out: BackboneOutput = self.backbone(
            pixel_values=backbone_pixel_values,
            qformer_input_ids=backbone_input_ids,
            qformer_attention_mask=backbone_attention_mask,
            debug=debug,
            **extra_backbone_inputs,
        )

        # The historical mode composes separate ITC image/text embeddings.
        # The dual-projection mode learns z_c=P_c(m) from the same joint ITM
        # feature as z_p=P_p(m). Single-modality modes use exactly one ITC
        # embedding for z_c; z_p consumes BLIP's null-modality joint feature or
        # Qwen's native single-modality hidden state.
        modality_weights = None
        if self.compositional_input_mode == "itm_joint":
            z_c = self.compositional(backbone_out.m)
        elif self.compositional_input_mode == "text_only":
            z_c = self.compositional(backbone_out.e_T)
        elif self.compositional_input_mode == "image_only":
            z_c = self.compositional(backbone_out.e_I)
        else:
            z_c, modality_weights = self.compositional.forward_with_modality_weights(
                backbone_out.e_I,
                backbone_out.e_T,
            )

        # Pragmatic branch. BLIP-2 consumes the possibly nulled joint Q-Former
        # representation above. Qwen has a separate ``joint_input_ids`` route,
        # so nulling ``qformer_input_ids`` does not remove member text from its
        # joint ``m``. In image-only/no-text mode use Qwen's native image-only
        # representation explicitly; otherwise text would leak through z_p.
        # This preserves historical BLIP-2 semantics while making the
        # information ablation equivalent across backbones.
        pragmatic_input = backbone_out.m
        if isinstance(self.backbone, Qwen3VLBackbone) and (
            self.compositional_input_mode in {"image_only", "text_only"}
        ):
            if self.compositional_input_mode == "image_only":
                pragmatic_input = backbone_out.m_image
            else:
                if backbone_out.m_text is None:
                    raise RuntimeError(
                        "Qwen text-only/no-image mode requires native m_text"
                    )
                pragmatic_input = backbone_out.m_text
        elif self.pragmatic_mode == "contrastive_image_residual":
            # stopgrad is Tensor.detach(): the image-only value is subtracted
            # in the forward pass but receives no gradient from this term.
            pragmatic_input = backbone_out.m - backbone_out.m_image.detach()
        z_p = self.pragmatic(pragmatic_input)

        z_p_image = None
        if self.pragmatic_mode == "teacher_alignment_relative":
            z_p_image = self.pragmatic(backbone_out.m_image)

        # Score
        s_imp, s_cos = self.scorer(z_c, z_p)

        if debug:
            logger.info(f"[Model] e_I: {backbone_out.e_I.shape}")
            logger.info(f"[Model] e_T: {backbone_out.e_T.shape}")
            logger.info(f"[Model] m (ITM): {backbone_out.m.shape}")
            logger.info(f"[Model] compositional input: {self.compositional_input_mode}")
            if self.compositional_input_mode == "text_only":
                logger.info("[Model] modality ablation: null image + real text")
                logger.info(
                    "[Model] z_p source: %s",
                    "native text-only feature"
                    if isinstance(self.backbone, Qwen3VLBackbone)
                    else "joint Q-Former with shared null image",
                )
            elif self.compositional_input_mode == "image_only":
                logger.info("[Model] modality ablation: real image + null text")
                logger.info(
                    "[Model] z_p source: %s",
                    "native image-only feature"
                    if isinstance(self.backbone, Qwen3VLBackbone)
                    else "joint Q-Former with shared null text",
                )
            logger.info(f"[Model] z_c: {z_c.shape}")
            logger.info(f"[Model] z_p: {z_p.shape}")
            logger.info(f"[Model] s_imp: {s_imp.shape}")
            logger.info(f"[Model] s_cos: {s_cos.shape}")
            if modality_weights is not None:
                logger.info(
                    "[Model] modality weights [text,image]: %s",
                    modality_weights.shape,
                )

        return ModelOutput(
            s_imp=s_imp,
            s_cos=s_cos,
            z_c=z_c,
            z_p=z_p,
            e_I=backbone_out.e_I,
            e_T=backbone_out.e_T,
            z_p_image=z_p_image,
            modality_weights=modality_weights,
        )

    def freeze_backbone(self):
        """Freeze backbone parameters."""
        self.backbone.freeze_backbone()

    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        self.backbone.unfreeze_backbone()

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return list of trainable parameters."""
        return [p for p in self.parameters() if p.requires_grad]
