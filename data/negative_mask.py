"""Negative mask builders for contrastive loss.

Two modes:
    1. "family": Simple family-based mask (different family = negative)
    2. "bert": BERT-based semantic similarity mask
        - Compute text similarity between families
        - Families with similarity > threshold are treated as "similar" (not negative)
        - Uses E-ID samples by default (explicit, image-independent)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

MaskMode = Literal["family", "bert"]


def build_family_mask(family_ids: torch.Tensor) -> torch.Tensor:
    """Simple family-based negative mask.

    Args:
        family_ids: [B] integer family IDs

    Returns:
        negative_mask: [B, B] boolean mask (True = different family = negative)
    """
    fam_expanded = family_ids.unsqueeze(0)  # [1, B]
    negative_mask = fam_expanded != fam_expanded.T  # [B, B]
    return negative_mask


def compute_family_similarity_bert(
    texts: list[str],
    family_ids: list[int],
    sample_types: list[int],
    model_name: str = "bert-base-uncased",
    use_e_id_only: bool = True,
    device: str = "cpu",
) -> dict[int, dict[int, float]]:
    """Compute pairwise family similarity using BERT embeddings.

    For each family, select representative text(s), compute BERT embeddings,
    and calculate cosine similarity between families.

    Args:
        texts: list of sample texts
        family_ids: list of family IDs for each sample
        sample_types: list of sample types (0=E-ID, 1=E-D, 2=I-ID, 3=I-D)
        model_name: BERT model name
        use_e_id_only: if True, only use E-ID samples for similarity
        device: compute device

    Returns:
        Nested dict: similarity[fam_i][fam_j] = cosine similarity
    """
    from transformers import AutoModel, AutoTokenizer

    E_ID = 0

    # Load BERT
    logger.info(f"Loading BERT model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    # Group texts by family
    family_texts: dict[int, list[str]] = {}
    for text, fam_id, s_type in zip(texts, family_ids, sample_types):
        if use_e_id_only and s_type != E_ID:
            continue
        if fam_id not in family_texts:
            family_texts[fam_id] = []
        family_texts[fam_id].append(text)

    # Compute family embeddings (average of representative texts)
    family_ids_unique = sorted(family_texts.keys())
    family_embeddings = {}

    with torch.no_grad():
        for fam_id in family_ids_unique:
            fam_texts = family_texts[fam_id]
            if not fam_texts:
                continue

            # Tokenize
            inputs = tokenizer(
                fam_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)

            # Get BERT embedding (use [CLS] token)
            outputs = model(**inputs)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]  # [n_texts, 768]

            # Average over texts in this family
            family_embeddings[fam_id] = cls_embeddings.mean(dim=0)  # [768]

    # Compute pairwise cosine similarity
    similarity = {}
    for fam_i in family_ids_unique:
        similarity[fam_i] = {}
        for fam_j in family_ids_unique:
            if fam_i == fam_j:
                similarity[fam_i][fam_j] = 1.0
            elif fam_j in family_embeddings and fam_i in family_embeddings:
                sim = F.cosine_similarity(
                    family_embeddings[fam_i].unsqueeze(0),
                    family_embeddings[fam_j].unsqueeze(0),
                ).item()
                similarity[fam_i][fam_j] = sim
            else:
                similarity[fam_i][fam_j] = 0.0

    return similarity


def build_bert_mask(
    family_ids: torch.Tensor,
    family_similarity: dict[int, dict[int, float]],
    threshold: float = 0.8,
) -> torch.Tensor:
    """BERT-based negative mask.

    Args:
        family_ids: [B] integer family IDs
        family_similarity: nested dict of pairwise family similarity
        threshold: similarity threshold; families with sim > threshold are NOT negatives

    Returns:
        negative_mask: [B, B] boolean mask (True = confirmed negative)
    """
    batch_size = len(family_ids)
    negative_mask = torch.zeros(batch_size, batch_size, dtype=torch.bool)

    for i in range(batch_size):
        for j in range(batch_size):
            fam_i = family_ids[i].item()
            fam_j = family_ids[j].item()

            if fam_i == fam_j:
                # Same family: not negative
                negative_mask[i, j] = False
            else:
                # Different family: check similarity
                sim = family_similarity.get(fam_i, {}).get(fam_j, 0.0)
                if sim > threshold:
                    # Too similar: not negative (ignore)
                    negative_mask[i, j] = False
                else:
                    # Confirmed different: negative
                    negative_mask[i, j] = True

    return negative_mask


class NegativeMaskBuilder:
    """Builds negative masks for contrastive loss.

    Supports two modes:
        - "family": simple family-based mask
        - "bert": BERT similarity-based mask with configurable threshold
    """

    def __init__(
        self,
        mode: MaskMode = "family",
        bert_model: str = "bert-base-uncased",
        similarity_threshold: float = 0.8,
        use_e_id_only: bool = True,
        cache_dir: str | None = None,
        device: str = "cpu",
    ):
        """
        Args:
            mode: "family" or "bert"
            bert_model: BERT model name for bert mode
            similarity_threshold: threshold for bert mode
            use_e_id_only: only use E-ID samples for bert similarity
            cache_dir: directory to cache similarity matrices
            device: compute device
        """
        self.mode = mode
        self.bert_model = bert_model
        self.similarity_threshold = similarity_threshold
        self.use_e_id_only = use_e_id_only
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.device = device

        # Cached similarity matrix
        self._family_similarity: dict[int, dict[int, float]] | None = None

    def compute_similarity(
        self,
        texts: list[str],
        family_ids: list[int],
        sample_types: list[int],
    ) -> dict[int, dict[int, float]]:
        """Compute family similarity using BERT.

        Args:
            texts: list of sample texts
            family_ids: list of family IDs
            sample_types: list of sample types

        Returns:
            Nested dict of pairwise family similarity
        """
        if self._family_similarity is not None:
            return self._family_similarity

        # Check cache
        if self.cache_dir and self.cache_dir.exists():
            cache_file = self.cache_dir / "family_similarity.pt"
            if cache_file.exists():
                logger.info(f"Loading cached family similarity from {cache_file}")
                self._family_similarity = torch.load(cache_file)
                return self._family_similarity

        # Compute similarity
        logger.info("Computing family similarity using BERT...")
        self._family_similarity = compute_family_similarity_bert(
            texts=texts,
            family_ids=family_ids,
            sample_types=sample_types,
            model_name=self.bert_model,
            use_e_id_only=self.use_e_id_only,
            device=self.device,
        )

        # Save cache
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = self.cache_dir / "family_similarity.pt"
            torch.save(self._family_similarity, cache_file)
            logger.info(f"Saved family similarity to {cache_file}")

        return self._family_similarity

    def build_mask(
        self,
        family_ids: torch.Tensor,
        texts: list[str] | None = None,
        sample_types: list[int] | None = None,
    ) -> torch.Tensor:
        """Build negative mask.

        Args:
            family_ids: [B] integer family IDs
            texts: list of sample texts (required for bert mode)
            sample_types: list of sample types (required for bert mode)

        Returns:
            negative_mask: [B, B] boolean mask
        """
        if self.mode == "family":
            return build_family_mask(family_ids)

        elif self.mode == "bert":
            if texts is None or sample_types is None:
                raise ValueError("texts and sample_types required for bert mode")

            # Compute similarity if not cached
            similarity = self.compute_similarity(
                texts=texts,
                family_ids=family_ids.tolist(),
                sample_types=sample_types,
            )

            return build_bert_mask(
                family_ids=family_ids,
                family_similarity=similarity,
                threshold=self.similarity_threshold,
            )

        else:
            raise ValueError(f"Unknown mode: {self.mode}")
