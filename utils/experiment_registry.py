"""Concurrency-safe experiment result registry for paper runs."""

from __future__ import annotations

import csv
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4


FIELDS = (
    "experiment_id", "group", "factor", "value", "data_version",
    "pragmatic_mode", "textaug", "paired_thn", "paired_vhn", "score_mode",
    "alignment_mode", "input_mode", "z_dim", "margin_intra", "margin_inter",
    "lambda_inter", "lambda_alignment", "intra_acc", "inter_acc",
    "balanced_acc", "vhn_acc", "vhn_pairs", "thn_acc", "thn_pairs",
    "pragmatic_acc", "hn_acc", "hn_pairs", "checkpoint",
    "test_json", "test_sha256", "results_dir", "updated_at_utc",
)


def _select(mapping: Any, path: str, default: Any = "") -> Any:
    value = mapping
    for part in path.split("."):
        try:
            value = value.get(part, default)
        except AttributeError:
            return default
        if value is default:
            return default
    return value


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    """Lock one byte so parallel GPU evaluations cannot corrupt the table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            if handle.tell() == handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _record(cfg: Any, results: dict[str, Any], results_dir: Path) -> dict[str, str]:
    experiment = cfg.get("experiment", {})
    metrics = results.get("learnable_score") or {}
    hn = _select(metrics, "hard_negative_ranking.all", {}) or {}
    vhn = _select(metrics, "hard_negative_ranking.vhn", {}) or {}
    thn = _select(metrics, "hard_negative_ranking.thn", {}) or {}
    metadata = results.get("evaluation_metadata") or {}
    ranking_hn = cfg.loss.ranking.get("hard_negatives", {})
    values = {
        "experiment_id": experiment.get("id", results_dir.name),
        "group": experiment.get("group", "unclassified"),
        "factor": experiment.get("factor", ""),
        "value": experiment.get("value", ""),
        "data_version": cfg.data.get("version", ""),
        "pragmatic_mode": cfg.model.pragmatic.get("mode", ""),
        "textaug": bool(cfg.data.get("text_augmentation", {}).get("enabled", False)),
        "paired_thn": bool(ranking_hn.get("thn", False)),
        "paired_vhn": bool(ranking_hn.get("vhn", False)),
        "score_mode": cfg.model.get("score_mode", ""),
        "alignment_mode": cfg.model.scorer.get("alignment_mode", "learned"),
        "input_mode": cfg.model.compositional.get("input_mode", ""),
        "z_dim": cfg.model.get("z_dim", ""),
        "margin_intra": cfg.loss.ranking.get("margin_imp", ""),
        "margin_inter": cfg.loss.ranking.get("margin_inter", ""),
        "lambda_inter": cfg.loss.ranking.get("lambda_inter", ""),
        "lambda_alignment": cfg.loss.teacher.get("lambda_alignment", ""),
        "intra_acc": metrics.get("intra_family_accuracy", ""),
        "inter_acc": metrics.get("inter_family_accuracy", ""),
        "balanced_acc": metrics.get("balanced_implicitness_accuracy", ""),
        "vhn_acc": vhn.get("combined_accuracy", ""),
        "vhn_pairs": vhn.get("combined_pairs", ""),
        "thn_acc": thn.get("combined_accuracy", ""),
        "thn_pairs": thn.get("combined_pairs", ""),
        "pragmatic_acc": metrics.get("pragmatic_accuracy", ""),
        "hn_acc": hn.get("combined_accuracy", ""),
        "hn_pairs": hn.get("combined_pairs", ""),
        "checkpoint": results.get("checkpoint_path", ""),
        "test_json": metadata.get("test_json", cfg.data.get("test_json", "")),
        "test_sha256": metadata.get("test_json_sha256", ""),
        "results_dir": str(results_dir.resolve()),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return {field: str(values.get(field, "")) for field in FIELDS}


def _write_csv_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_markdown_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    visible = (
        "experiment_id", "factor", "value", "intra_acc", "inter_acc",
        "balanced_acc", "vhn_acc", "vhn_pairs", "pragmatic_acc",
        "score_mode", "z_dim",
        "results_dir",
    )
    escape = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
    lines = [
        "# Experiment results",
        "",
        "此表由 `evaluate.py` 自动生成；同一实验与测试集重复评测时覆盖原行。",
        "",
        "| " + " | ".join(visible) + " |",
        "| " + " | ".join("---" for _ in visible) + " |",
    ]
    lines.extend(
        "| " + " | ".join(escape(row[field]) for field in visible) + " |"
        for row in rows
    )
    lines.append("")
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text("\n".join(lines), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def update_experiment_registry(cfg: Any, results: dict[str, Any], results_dir: Path) -> Path | None:
    """Upsert a completed evaluation into CSV and human-readable Markdown."""
    registry = cfg.get("experiment_registry", {})
    if not bool(registry.get("enabled", False)):
        return None
    table_dir = Path(registry.get("table_dir", "results/experiment_registry"))
    table_dir.mkdir(parents=True, exist_ok=True)
    csv_path = table_dir / "experiments.csv"
    markdown_path = table_dir / "experiments.md"
    lock_path = table_dir / ".experiments.lock"
    incoming = _record(cfg, results, results_dir)
    key = (incoming["experiment_id"], incoming["test_sha256"], incoming["test_json"])

    with _exclusive_lock(lock_path):
        rows: list[dict[str, str]] = []
        if csv_path.is_file():
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = [dict(row) for row in csv.DictReader(handle)]
        rows = [
            row for row in rows
            if (row.get("experiment_id", ""), row.get("test_sha256", ""), row.get("test_json", "")) != key
        ]
        rows.append(incoming)
        rows.sort(key=lambda row: (row.get("experiment_id", ""), row.get("test_json", "")))
        _write_csv_atomic(csv_path, rows)
        _write_markdown_atomic(markdown_path, rows)
    return csv_path
