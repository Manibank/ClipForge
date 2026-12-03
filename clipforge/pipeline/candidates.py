"""
Candidate generation stage.
- Peak detection in signal score timeline
- Window expansion around peaks with pre-roll
- Boundary extension to sentence/payoff using transcript word timestamps
- Non-max suppression (min_gap_s)
- Outputs candidates.json (id, start, end, signal breakdown, transcript excerpt)
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from clipforge.config import ClipForgeConfig
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.pipeline.signals import SignalsTimeline
from clipforge.pipeline.transcribe import TranscriptResult

log = get_logger("pipeline.candidates")


@dataclass
class CandidateClip:
    id: str
    source_id: str
    start: float
    end: float
    duration: float
    peak_score: float
    peak_second: int
    signals_summary: Dict[str, float]
    transcript_excerpt: str
    suggested_type: str = "funny"


def _find_peaks(scores: np.ndarray, threshold: float = 0.15) -> List[int]:
    """Simple 1D local peak detection."""
    peaks: List[int] = []
    n = len(scores)
    for i in range(1, n - 1):
        if scores[i] > threshold and scores[i] >= scores[i - 1] and scores[i] >= scores[i + 1]:
            peaks.append(i)
    if not peaks and n > 0:
        # Fallback to absolute max if no local peaks
        best = int(np.argmax(scores))
        if scores[best] > 0.05:
            peaks.append(best)
    return peaks


def _snap_to_words(
    raw_start: float,
    raw_end: float,
    transcript: TranscriptResult,
    source_dur: float,
    min_dur: float = 15.0,
    max_dur: float = 60.0,
) -> Tuple[float, float, str]:
    """Snap start to nearest word start and end to nearest word end."""
    words = transcript.words
    if not words:
        start = max(0.0, raw_start)
        end = min(source_dur, max(start + min_dur, raw_end))
        return start, end, ""

    # Find nearest word start to raw_start
    best_start = words[0].start
    min_start_diff = float("inf")
    for w in words:
        diff = abs(w.start - raw_start)
        if diff < min_start_diff:
            min_start_diff = diff
            best_start = w.start

    # Find nearest word end to raw_end
    best_end = words[-1].end
    min_end_diff = float("inf")
    for w in words:
        if w.end >= (best_start + min_dur * 0.7):
            diff = abs(w.end - raw_end)
            if diff < min_end_diff:
                min_end_diff = diff
                best_end = w.end

    # Enforce global bounds
    best_start = max(0.0, best_start)
    dur = best_end - best_start
    if dur < min_dur:
        best_end = min(source_dur, best_start + min_dur)
    elif dur > max_dur:
        best_end = best_start + max_dur

    # Extract transcript excerpt
    excerpt_words = [w.word for w in words if w.start >= (best_start - 0.2) and w.end <= (best_end + 0.2)]
    excerpt = " ".join(excerpt_words)
    return float(round(best_start, 2)), float(round(best_end, 2)), excerpt


def generate_candidates(
    timeline: SignalsTimeline,
    transcript: TranscriptResult,
    cfg: ClipForgeConfig,
    work_dir: Path,
) -> List[CandidateClip]:
    """Extract, expand, suppress, and rank candidate clips."""
    candidates_json = work_dir / "candidates.json"
    if candidates_json.exists():
        log.info("Loading cached candidates for %s", timeline.source_id)
        with open(candidates_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [CandidateClip(**c) for c in data]

    scores = timeline.get_score_array()
    if len(scores) == 0:
        return []

    peaks = _find_peaks(scores)
    # Sort peaks descending by score
    peaks.sort(key=lambda p: float(scores[p]), reverse=True)

    min_gap = cfg.candidates.min_gap_s
    preroll_min, preroll_max = cfg.candidates.preroll_s
    hours = max(0.1, timeline.duration_s / 3600.0)
    max_candidates = max(3, int(cfg.candidates.per_hour * hours))

    suppressed_peaks: List[int] = []
    for p in peaks:
        # Check non-max suppression gap
        if any(abs(p - sp) < min_gap for sp in suppressed_peaks):
            continue
        suppressed_peaks.append(p)
        if len(suppressed_peaks) >= (max_candidates * 2):
            break

    from clipforge.pipeline.timings import make_rich_progress

    candidates: List[CandidateClip] = []
    cand_idx = 1

    with make_rich_progress() as prog:
        total_target = min(max_candidates, len(suppressed_peaks)) or 1
        task = prog.add_task("Scoring candidates", total=total_target)

        for p in suppressed_peaks:
            peak_score = float(scores[p])
            sec_obj = timeline.seconds[p]

            # Determine suggested type from signal components
            if sec_obj.laughter_like > 0.35:
                s_type = "funny"
            elif sec_obj.speech_burst > 0.4:
                s_type = "hype"
            elif sec_obj.audio_energy > 0.5:
                s_type = "suspense"
            else:
                s_type = "funny"

            # Pre-roll window
            preroll = (preroll_min + preroll_max) / 2.0
            target_dur = 22.0 if s_type == "funny" else 20.0
            raw_start = max(0.0, float(p) - preroll)
            raw_end = min(timeline.duration_s, raw_start + target_dur)

            start, end, excerpt = _snap_to_words(
                raw_start, raw_end, transcript, timeline.duration_s, min_dur=15.0, max_dur=60.0
            )

            candidates.append(
                CandidateClip(
                    id=f"c{cand_idx:03d}",
                    source_id=timeline.source_id,
                    start=start,
                    end=end,
                    duration=round(end - start, 2),
                    peak_score=round(peak_score, 3),
                    peak_second=p,
                    signals_summary={
                        "audio_energy": round(sec_obj.audio_energy, 2),
                        "laughter_like": round(sec_obj.laughter_like, 2),
                        "speech_burst": round(sec_obj.speech_burst, 2),
                        "chat_velocity": round(sec_obj.chat_velocity, 2),
                    },
                    transcript_excerpt=excerpt,
                    suggested_type=s_type,
                )
            )
            prog.update(task, advance=1)
            cand_idx += 1
            if len(candidates) >= max_candidates:
                break

    # Save cache
    with open(candidates_json, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in candidates], f, indent=2)

    log.info("Generated %d candidate clips for %s", len(candidates), timeline.source_id)
    return candidates
