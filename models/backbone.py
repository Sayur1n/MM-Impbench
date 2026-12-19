"""BLIP-2 retrieval backbone wrapper.

Uses the official ``Salesforce/blip2-itm-vit-g`` retrieval checkpoint,
loaded as ``Blip2ForImageTextRetrieval`` with its **own** config (no
manual ``use_qformer_text_input`` override, no OPT language model).

Outputs (all sample-level [B, D]):
    e_I      – image-only ITC embedding (normalized, D_proj)
    e_T      – text-only  ITC embedding (normalized, D_proj)
    m_image  – image-only Q-Former pooled hidden state (D_q)
    m_text   – text-only Q-Former pooled hidden state (D_q)
    m        – joint (query+text) Q-Former pooled hidden state (D_q)
    v        – raw vision encoder pooled output (D_v)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import (
    Blip2Config,
    Blip2ForImageTextRetrieval,
    Blip2Processor,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------
@dataclass
class BackboneOutput:
    """All outputs are sample-level embeddings [B, D]."""

    e_I: torch.Tensor       # [B, D_proj]  image-only ITC (normalized)
    e_T: torch.Tensor       # [B, D_proj]  text-only  ITC (normalized)
    m_image: torch.Tensor   # [B, D_q]     image-only Q-Former pooled
    m: torch.Tensor         # [B, D_q]     joint query+text Q-Former pooled
    v: torch.Tensor         # [B, D_v]     raw vision encoder pooled
    m_text: Optional[torch.Tensor] = None  # [B, D_q] native text-only hidden


# ---------------------------------------------------------------------------
# Core wrapper
# ---------------------------------------------------------------------------
class BLIP2Backbone(nn.Module):
    """Frozen BLIP-2 retrieval backbone.

    Loads ``Salesforce/blip2-itm-vit-g`` **without** modifying its config.
    The checkpoint's own ``Blip2Processor`` provides the matching tokenizer
    (BertTokenizerFast, vocab ≈ 30 523).
    """

    def __init__(
        self,
        model_name: str = "Salesforce/blip2-itm-vit-g",
        freeze: bool = True,
        pooling: str = "mean",
    ):
        super().__init__()
        self.model_name = model_name
        self.freeze = freeze
        self.pooling = pooling

        # ---- load with audit --------------------------------------------------
        local_files_only = os.environ.get("HF_HUB_OFFLINE") == "1"
        model, loading_info = Blip2ForImageTextRetrieval.from_pretrained(
            model_name, output_loading_info=True,
            local_files_only=local_files_only,
        )
        self.blip2 = model

        missing = loading_info.get("missing_keys", [])
        unexpected = loading_info.get("unexpected_keys", [])
        mismatched = loading_info.get("mismatched_keys", [])
        if missing:
            raise RuntimeError(f"Missing keys in {model_name}: {missing}")
        if mismatched:
            raise RuntimeError(f"Mismatched keys in {model_name}: {mismatched}")
        if unexpected:
            # OPT/LM keys are expected to be absent from a retrieval checkpoint;
            # log but do not fail.
            logger.info("Unexpected keys (ignored): %s", unexpected[:20])

        # ---- sub-module aliases -----------------------------------------------
        self.vision_model = self.blip2.vision_model
        self.qformer = self.blip2.qformer
        self.embeddings = self.blip2.embeddings   # Blip2TextEmbeddings
        self.query_tokens = self.blip2.query_tokens
        self.vision_projection = self.blip2.vision_projection
        self.text_projection = self.blip2.text_projection

        # ---- processor / tokenizer --------------------------------------------
        self.processor = Blip2Processor.from_pretrained(
            model_name, local_files_only=local_files_only,
        )
        self.qformer_tokenizer = self.processor.tokenizer

        # Sanity: tokenizer vocab vs embedding rows
        emb_rows = self.embeddings.word_embeddings.weight.shape[0]
        tok_vocab = len(self.qformer_tokenizer)
        if emb_rows != tok_vocab:
            # BERT-family tokenizers sometimes report vocab+special; just warn.
            logger.warning(
                "Embedding rows (%d) != tokenizer vocab (%d). "
                "This is expected for BERT-based tokenizers with extra specials.",
                emb_rows, tok_vocab,
            )

        # ---- dimensions (auto-read) ------------------------------------------
        cfg: Blip2Config = self.blip2.config
        self.vision_dim: int = cfg.vision_config.hidden_size
        self.qformer_dim: int = cfg.qformer_config.hidden_size
        self.itc_dim: int = cfg.image_text_hidden_size  # D_proj

        if freeze:
            self._freeze()

    # ---- freeze helpers ------------------------------------------------------
    def _freeze(self):
        for p in self.blip2.parameters():
            p.requires_grad = False

    def freeze_backbone(self):
        self._freeze()
        self.freeze = True

    def unfreeze_backbone(self):
        for p in self.blip2.parameters():
            p.requires_grad = True
        self.freeze = False

    def train(self, mode: bool = True) -> "BLIP2Backbone":
        # Frozen backbone stays in eval (affects BN / dropout inside Q-Former).
        super().train(False if self.freeze else mode)
        return self

    # ---- pooling -------------------------------------------------------------
    def _pool(
        self,
        x: torch.Tensor,
        pooling: Optional[str] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """[B, N, D] → [B, D].  Mask-aware mean pooling when mask is given."""
        mode = pooling or self.pooling
        if mode == "mean":
            if attention_mask is None:
                return x.mean(dim=1)
            mask = attention_mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        elif mode == "cls":
            return x[:, 0, :]
        elif mode == "last":
            if attention_mask is None:
                return x[:, -1, :]
            idx = attention_mask.sum(dim=1).clamp_min(1) - 1
            return x[torch.arange(x.shape[0], device=x.device), idx]
        raise ValueError(f"Unknown pooling: {mode}")

    # ---- tokenization --------------------------------------------------------
    def tokenize_for_qformer(
        self, texts: list[str], max_length: int = 128,
    ) -> dict[str, torch.Tensor]:
        """Tokenize *texts* with the checkpoint's own Q-Former tokenizer."""
        enc = self.qformer_tokenizer(
            texts, padding="max_length", max_length=max_length,
            truncation=True, return_tensors="pt",
        )
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    def make_null_text_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace sample text with one shared tokenizer-valid empty sequence.

        The returned tensors retain the original padded shape so the normal
        joint Q-Former/ITM-style path can run unchanged.  Only special tokens
        are attended; all lexical sample information is removed.
        """
        del attention_mask
        pad_id = self.qformer_tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0
        null_ids = torch.full_like(input_ids, int(pad_id))
        null_mask = torch.zeros_like(input_ids)

        special_ids = [
            self.qformer_tokenizer.cls_token_id,
            self.qformer_tokenizer.sep_token_id,
        ]
        special_ids = [token_id for token_id in special_ids if token_id is not None]
        if not special_ids:
            fallback = self.qformer_tokenizer.unk_token_id
            special_ids = [pad_id if fallback is None else fallback]
        for position, token_id in enumerate(special_ids[:input_ids.shape[1]]):
            null_ids[:, position] = int(token_id)
            null_mask[:, position] = 1
        return null_ids, null_mask

    # ---- text-only helper (for teacher) --------------------------------------
    def _encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Text-only Q-Former path (no image cross-attention).

        Returns (e_T, text_pooled, text_hidden_state).
        """
        text_embeds = self.embeddings(input_ids=input_ids)           # [B, N_t, D_q]
        text_outputs = self.qformer(
            query_embeds=text_embeds,
            query_length=0,            # text-only: no cross-attention
            attention_mask=attention_mask,
            return_dict=True,
        )
        text_hidden = text_outputs.last_hidden_state                 # [B, N_t, D_q]
        text_pooled = self._pool(text_hidden, attention_mask=attention_mask)  # [B, D_q]
        e_T = nn.functional.normalize(self.text_projection(text_pooled), dim=-1)  # [B, D_proj]
        return e_T, text_pooled, text_hidden

    @torch.no_grad()
    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Public text-only API (always no-grad, for teacher targets)."""
        e_T, _, _ = self._encode_text(input_ids, attention_mask)
        return e_T.detach()

    # ---- forward -------------------------------------------------------------
    def forward(
        self,
        pixel_values: torch.Tensor,
        qformer_input_ids: torch.Tensor,
        qformer_attention_mask: torch.Tensor,
        debug: bool = False,
    ) -> BackboneOutput:
        """
        Args:
            pixel_values:          [B, 3, H, W]
            qformer_input_ids:     [B, N_t]  (Q-Former BERT tokenizer)
            qformer_attention_mask:[B, N_t]

        Returns:
            BackboneOutput with e_I, e_T, m_image, m, v
        """
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            B = pixel_values.shape[0]

            # ======== 1. Vision Encoder ========
            vision_out = self.vision_model(pixel_values=pixel_values)
            image_embeds = vision_out.last_hidden_state          # [B, N_v, D_v]
            img_attn = torch.ones(
                image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device,
            )
            v = self._pool(image_embeds)                         # [B, D_v]

            # ======== 2. Image-only path (ITC image side) ========
            #   query tokens cross-attend to vision; no text involved.
            img_query = self.query_tokens.expand(B, -1, -1)      # [B, N_q, D_q]
            img_qf_out = self.qformer(
                query_embeds=img_query,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=img_attn,
                return_dict=True,
            )
            img_qf_hidden = img_qf_out.last_hidden_state         # [B, N_q, D_q]
            m_image = self._pool(img_qf_hidden)                  # [B, D_q]
            e_I = nn.functional.normalize(
                self.vision_projection(m_image), dim=-1,
            )                                                    # [B, D_proj]

            # ======== 3. Text-only path (ITC text side) ========
            #   Text tokens self-attend; no image cross-attention.
            e_T, m_text, _ = self._encode_text(
                qformer_input_ids, qformer_attention_mask,
            )                                                    # [B, D_proj]

            # ======== 4. Joint / ITM-style path ========
            #   Concatenate [query_tokens, text_embeddings] as Q-Former input.
            #   query tokens cross-attend to vision; text tokens self-attend only.
            #   Only the query portion is pooled → m.
            query_embeds = self.embeddings(
                input_ids=qformer_input_ids,
                query_embeds=self.query_tokens.expand(B, -1, -1),
            )  # [B, N_q + N_t, D_q]  (Blip2TextEmbeddings concatenates)

            # Build combined attention mask: [ones_for_queries | text_mask]
            N_q = self.query_tokens.shape[1]
            q_mask = torch.ones(B, N_q, dtype=torch.long, device=pixel_values.device)
            joint_attn = torch.cat([q_mask, qformer_attention_mask], dim=1)  # [B, N_q+N_t]

            joint_out = self.qformer(
                query_embeds=query_embeds,
                query_length=N_q,
                attention_mask=joint_attn,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=img_attn,
                return_dict=True,
            )
            # Only pool the query-token portion (first N_q tokens)
            m = self._pool(joint_out.last_hidden_state[:, :N_q, :])  # [B, D_q]

        # ---- debug -----------------------------------------------------------
        if debug:
            logger.info("[Backbone] image_embeds:    %s", image_embeds.shape)
            logger.info("[Backbone] v:               %s", v.shape)
            logger.info("[Backbone] img_qf_hidden:   %s", img_qf_hidden.shape)
            logger.info("[Backbone] m_image:         %s", m_image.shape)
            logger.info("[Backbone] e_I:             %s", e_I.shape)
            logger.info("[Backbone] e_T:             %s", e_T.shape)
            logger.info("[Backbone] joint query_embeds: %s", query_embeds.shape)
            logger.info("[Backbone] joint_out (q):   %s", joint_out.last_hidden_state[:, :N_q, :].shape)
            logger.info("[Backbone] m (joint pooled): %s", m.shape)

        return BackboneOutput(
            e_I=e_I, e_T=e_T, m_image=m_image, m=m, v=v, m_text=m_text,
        )

    # ---- utils ---------------------------------------------------------------
    def get_dimensions(self) -> dict:
        return {
            "vision_dim": self.vision_dim,
            "qformer_dim": self.qformer_dim,
            "itc_dim": self.itc_dim,
        }
