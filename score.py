"""Standalone inference script to score image-text pairs with MM-ImpScore.

Supports any checkpoint trained with ``train.py`` (both BLIP-2 and
Qwen3-VL-Embedding-8B backbones) and outputs a continuous implicitness
score ``s_imp`` in [0, 2].

Examples:
    # Score a single image-text pair
    python score.py --checkpoint checkpoints/blip2/best.pt \\
        --image path/to/image.jpg --text "Chinatown's gastronomic delights."

    # Score a JSONL file of {"id": ..., "image": ..., "text": ...} records
    python score.py --checkpoint checkpoints/blip2/best.pt \\
        --input samples.jsonl --output scores.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from PIL import Image, ImageFile

from utils import (
    build_model,
    checkpoint_model_state,
    load_checkpoint_config,
    load_trainable_state_dict,
)
from utils.inputs import encode_model_inputs, move_to_device

ImageFile.LOAD_TRUNCATED_IMAGES = True

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@torch.inference_mode()
def score_pair(
    model,
    processor,
    qformer_tokenizer,
    image_path: Path,
    text: str,
    device: torch.device,
    max_text_length: int = 128,
) -> float:
    """Compute the scalar MM-ImpScore for one image-text pair."""
    image = Image.open(image_path).convert("RGB")
    inputs = move_to_device(
        encode_model_inputs(
            processor=processor,
            qformer_tokenizer=qformer_tokenizer,
            image=image,
            text=text,
            max_text_length=max_text_length,
        ),
        device,
    )
    output = model(**inputs)
    return float(output.s_imp.item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute MM-ImpScore implicitness scores for image-text pairs."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a trained MM-ImpScore checkpoint (e.g. checkpoints/blip2/best.pt).",
    )
    parser.add_argument(
        "--backbone-path",
        type=str,
        default=None,
        help="Optional local path or Hugging Face ID overriding backbone.model_name.",
    )
    parser.add_argument("--image", type=Path, default=None, help="Single image path.")
    parser.add_argument("--text", type=str, default=None, help="Text paired with --image.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input JSONL file with fields 'image' (or 'image_path') and 'text'.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path when using --input.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Optional root directory prepended to relative image paths.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (default: cuda if available else cpu).",
    )
    return parser.parse_args()


def _resolve_image_path(raw_path: str | Path, image_root: Path | None) -> Path:
    path = Path(raw_path)
    if not path.is_absolute() and not path.is_file() and image_root is not None:
        candidate = image_root / path
        if candidate.is_file():
            return candidate
    return path


def main() -> None:
    args = parse_args()
    if args.input is None and (args.image is None or args.text is None):
        raise SystemExit("Provide either (--image and --text) or --input <jsonl>.")
    if args.input is not None and args.output is None:
        raise SystemExit("--output is required when using --input.")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    cfg = load_checkpoint_config(checkpoint_path)
    if args.backbone_path is not None:
        cfg.backbone.model_name = args.backbone_path

    device = torch.device(args.device)
    model = build_model(cfg)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    load_trainable_state_dict(model, checkpoint_model_state(checkpoint))
    model = model.to(device).eval()

    processor = model.backbone.processor
    qformer_tokenizer = model.backbone.qformer_tokenizer
    max_text_length = int(cfg.data.get("max_text_length", 128))

    if args.input is None:
        img_path = _resolve_image_path(args.image, args.image_root)
        score = score_pair(
            model, processor, qformer_tokenizer, img_path, args.text, device, max_text_length
        )
        result = {
            "image": str(img_path),
            "text": args.text,
            "s_imp": round(score, 6),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open("r", encoding="utf-8") as fin,
        args.output.open("w", encoding="utf-8") as fout,
    ):
        for idx, line in enumerate(fin, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            raw_img = row.get("image") or row.get("image_path")
            text = str(row.get("text") or "")
            img_path = _resolve_image_path(raw_img, args.image_root)
            try:
                score = score_pair(
                    model, processor, qformer_tokenizer, img_path, text, device, max_text_length
                )
                out = {
                    **row,
                    "s_imp": round(score, 6),
                }
            except Exception as exc:
                logger.warning("Failed on row %d (%s): %s", idx, raw_img, exc)
                out = {**row, "s_imp": None, "error": str(exc)}
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            if idx % 100 == 0:
                logger.info("Scored %d rows...", idx)
    logger.info("Saved scores to %s", args.output)


if __name__ == "__main__":
    main()
