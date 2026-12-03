"""
Taste memory: user ratings/labels become few-shot examples for the judge,
plus a small calibrated linear model learned from those ratings.
"""
from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from clipforge.config import ClipForgeConfig, ROOT, resolve
from clipforge.evalkit.logging_helpers import get_logger

log = get_logger("pipeline.taste")

CSV_FIELDS = [
    "clip_id", "scores", "rating", "timestamp", "note",
    "primary_emotion", "humor_type", "transcript",
]


def _project_csv(project_dir: Path) -> Path:
    return Path(project_dir) / "clip-labels.csv"


def _global_cache(cfg: ClipForgeConfig) -> Path:
    return resolve(cfg.paths.cache) / "taste_examples.json"


def _rating_value(rating: Any) -> float:
    s = str(rating).strip().lower()
    if s == "up":
        return 9.0
    if s == "down":
        return 2.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _load_global(cfg: ClipForgeConfig) -> List[Dict[str, Any]]:
    path = _global_cache(cfg)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception as e:
        log.warning("Could not read taste cache: %s", e)
        return []


def _save_global(cfg: ClipForgeConfig, examples: List[Dict[str, Any]]) -> None:
    path = _global_cache(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(examples[-500:], indent=2), encoding="utf-8")


def record_label(
    cfg: ClipForgeConfig,
    project_dir: Path,
    clip_id: str,
    rating: Any,
    note: str = "",
    score: float = 0.0,
    scores_summary: Optional[Dict[str, Any]] = None,
    transcript: str = "",
    primary_emotion: Optional[str] = None,
    humor_type: Optional[str] = None,
) -> None:
    """Upsert one labelled clip in projects/<p>/clip-labels.csv + global cache."""
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    csv_file = _project_csv(project_dir)

    rows: List[Dict[str, Any]] = []
    if csv_file.exists() and csv_file.stat().st_size > 0:
        with open(csv_file, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    row = next((r for r in rows if r.get("clip_id") == clip_id), None)
    if row is None:
        row = {k: "" for k in CSV_FIELDS}
        row["clip_id"] = clip_id
        rows.append(row)
    row["scores"] = json.dumps(scores_summary if scores_summary is not None else {"score": score}, ensure_ascii=False)
    row["rating"] = str(rating)
    row["timestamp"] = datetime.now(timezone.utc).isoformat()
    row["note"] = note
    row["primary_emotion"] = primary_emotion or row.get("primary_emotion", "")
    row["humor_type"] = humor_type or row.get("humor_type", "")
    row["transcript"] = transcript or row.get("transcript", "")

    with open(csv_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CSV_FIELDS})

    examples = _load_global(cfg)
    key = f"{project_dir.name}/{clip_id}"
    examples = [e for e in examples if e.get("key") != key]
    examples.append({
        "key": key,
        "project": project_dir.name,
        "clip_id": clip_id,
        "rating": _rating_value(rating),
        "transcript": transcript,
        "primary_emotion": primary_emotion,
        "humor_type": humor_type,
        "note": note,
        "ts": datetime.now(timezone.utc).isoformat(),
    })
    _save_global(cfg, examples)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def similar_examples(cfg: ClipForgeConfig, text: str, limit: int = 3) -> List[Dict[str, Any]]:
    """BM25 over past labelled transcripts, preferring clearly good/bad examples."""
    examples = [e for e in _load_global(cfg) if e.get("transcript")]
    if not examples or not (text or "").strip():
        return []
    try:
        from clipforge.knowledge.store import BM25Index, DocumentChunk

        index = BM25Index()
        chunks = [
            DocumentChunk(
                id=str(i),
                doc_name=f"{e.get('project', '')}/{e.get('clip_id', '')}",
                chunk_index=0,
                text=str(e["transcript"]),
                token_count=len(_tokenize(str(e["transcript"]))),
            )
            for i, e in enumerate(examples)
        ]
        index.build(chunks)
        scored = index.search(text, top_k=min(len(examples), max(limit * 3, limit)))
        ranked = [examples[int(c.id)] for c, _ in scored]
    except Exception as e:
        log.debug("BM25 taste search failed: %s", e)
        ranked = examples[-limit:]

    good = [e for e in ranked if float(e.get("rating", 0)) >= 8][:2]
    bad = [e for e in ranked if float(e.get("rating", 0)) <= 3][:1]
    picked = good + [e for e in ranked if e not in good and e not in bad][: max(0, limit - len(good) - len(bad))] + bad
    return picked[:limit]


def format_similar_examples(cfg: ClipForgeConfig, text: str, limit: int = 3) -> str:
    picked = similar_examples(cfg, text, limit=limit)
    if not picked:
        return ""
    lines = ["## Examples from this creator's past ratings"]
    for e in picked:
        label = e.get("primary_emotion") or "unlabelled"
        humor = e.get("humor_type") or "none"
        lines.append(
            f"- rating {e.get('rating')}/10, emotion={label}, humor={humor}: "
            f"\"{str(e.get('transcript', ''))[:220]}\""
        )
    return "\n".join(lines)


def _pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx and dy else 0.0


def calibrate(project_dir: Path, cfg: ClipForgeConfig) -> Dict[str, Any]:
    """
    Fit a simple linear model from judge axes + signal features to user ratings.
    Requires at least 20 ratings. Saves config/calibration.json and returns stats.
    """
    import numpy as np

    project_dir = Path(project_dir)
    csv_file = _project_csv(project_dir)
    if not csv_file.exists():
        return {"ok": False, "reason": "no clip-labels.csv yet"}
    with open(csv_file, "r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if _rating_value(r.get("rating")) > 0]
    if len(rows) < 20:
        return {"ok": False, "reason": f"need at least 20 ratings, found {len(rows)}"}

    judgments: Dict[str, Dict[str, Any]] = {}
    for jf in (project_dir / "work").glob("*/judgments.json"):
        try:
            for j in json.loads(jf.read_text(encoding="utf-8")):
                judgments[str(j.get("candidate_id"))] = j
        except Exception:
            continue

    feature_names = [
        "hook", "payoff", "standalone", "emotion", "shareability",
        "audio_energy", "laughter_like", "speech_burst", "chat_velocity",
    ]
    X: List[List[float]] = []
    y: List[float] = []
    baseline: List[float] = []
    for row in rows:
        clip_id = str(row.get("clip_id"))
        try:
            summary = json.loads(row.get("scores") or "{}")
        except Exception:
            summary = {}
        j = judgments.get(clip_id, {})
        scores = j.get("scores") or {}
        feat = [
            float(scores.get("hook", 5)),
            float(scores.get("payoff", 5)),
            float(scores.get("standalone", 5)),
            float(scores.get("emotion", 5)),
            float(scores.get("shareability", 5)),
            float(summary.get("audio_energy", 0)),
            float(summary.get("laughter_like", 0)),
            float(summary.get("speech_burst", 0)),
            float(summary.get("chat_velocity", 0)),
        ]
        X.append(feat)
        y.append(_rating_value(row.get("rating")))
        baseline.append(sum(feat[:5]) / 5.0)

    Xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float)
    # Standardize so features with different scales are comparable.
    mean = Xa.mean(axis=0)
    std = Xa.std(axis=0)
    std[std == 0] = 1.0
    Z = (Xa - mean) / std
    Za = np.column_stack([np.ones(len(Z)), Z])
    weights, *_ = np.linalg.lstsq(Za, ya, rcond=None)
    preds = Za @ weights

    corr_before = _pearson(baseline, y)
    corr_after = _pearson([float(p) for p in preds], y)
    out = {
        "ok": True,
        "n": len(rows),
        "feature_names": feature_names,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "intercept": float(weights[0]),
        "weights": {name: float(w) for name, w in zip(feature_names, weights[1:])},
        "corr_before": round(corr_before, 3),
        "corr_after": round(corr_after, 3),
    }
    path = ROOT / "config" / "calibration.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log.info("Calibration saved to %s (before %.2f -> after %.2f)", path, corr_before, corr_after)
    return out
