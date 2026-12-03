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
import re
from dataclasses import asdict, dataclass, field, replace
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
    reason: str = ""
    quote: str = ""
    signal_families: int = 0
    # Populated by the Phase B judge / user labels.
    overall: Optional[float] = None
    primary_emotion: Optional[str] = None
    emotion_label: Optional[str] = None
    intensity: int = 5
    humor_type: Optional[str] = None
    punchline_quote: str = ""
    status: str = "accepted"     # accepted | rejected | gate_failed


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


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def verify_quote_in_transcript(quote: str, transcript_text: str) -> bool:
    """Return True if verbatim quote is found in transcript text (normalized)."""
    nq = _norm_text(quote)
    if not nq or len(nq) < 4:
        return False
    nt = _norm_text(transcript_text)
    return nq in nt


def is_letterboxed_or_static(video_path: Optional[Path], timestamp_s: float) -> bool:
    """
    Cheap frame check to skip letterboxed cutscenes or static menus.
    Returns False if video_path is missing or unreadable.
    """
    if not video_path or not Path(video_path).exists():
        return False
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_s) * 1000.0)
        ok1, f1 = cap.read()
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_s + 1.0) * 1000.0)
        ok2, f2 = cap.read()
        cap.release()
        if not ok1 or f1 is None:
            return False
        h, w = f1.shape[:2]
        if h >= 60:
            bar_h = max(4, int(h * 0.10))
            top_mean = float(np.mean(f1[:bar_h, :]))
            bot_mean = float(np.mean(f1[h - bar_h :, :]))
            mid_mean = float(np.mean(f1[bar_h : h - bar_h, :]))
            # Letterboxed cutscene: dark top & bottom bars with brighter middle
            if top_mean < 12.0 and bot_mean < 12.0 and mid_mean > 25.0:
                return True
        if ok2 and f2 is not None:
            diff = float(np.mean(np.abs(f1.astype(np.float32) - f2.astype(np.float32))))
            if diff < 0.8:
                return True
    except Exception:
        return False
    return False


def snap_to_sentence_boundaries(
    raw_start: float,
    raw_end: float,
    transcript: TranscriptResult,
    source_dur: float,
    min_dur: float = 15.0,
    max_dur: float = 60.0,
) -> Tuple[float, float, str]:
    """
    Snap start to a sentence beginning (just before setup) and end to a sentence ending
    (right after payoff) using Whisper word timestamps and punctuation/pause gaps.
    """
    words = transcript.words
    if not words:
        start = max(0.0, raw_start)
        end = min(source_dur, max(start + min_dur, raw_end))
        return float(round(start, 2)), float(round(min(source_dur, end), 2)), ""

    # Identify sentence-start indices and sentence-end indices
    sent_starts: List[int] = [0]
    sent_ends: List[int] = []
    for i, w in enumerate(words):
        txt = w.word.strip()
        is_punct_end = txt.endswith((".", "!", "?"))
        has_pause = (i + 1 < len(words)) and ((words[i + 1].start - w.end) > 0.6)
        if is_punct_end or has_pause:
            sent_ends.append(i)
            if i + 1 < len(words):
                sent_starts.append(i + 1)
    if not sent_ends or sent_ends[-1] != len(words) - 1:
        sent_ends.append(len(words) - 1)

    # Pick sentence start closest to raw_start (preferring within +-6s)
    best_start_idx = min(sent_starts, key=lambda idx: abs(words[idx].start - raw_start))
    if abs(words[best_start_idx].start - raw_start) > 8.0:
        best_start_idx = min(range(len(words)), key=lambda idx: abs(words[idx].start - raw_start))
    best_start = max(0.0, words[best_start_idx].start)

    # Pick sentence end closest to raw_end that keeps duration >= min_dur * 0.7
    valid_ends = [idx for idx in sent_ends if words[idx].end >= best_start + min_dur * 0.7 and (words[idx].end - best_start) <= max_dur]
    if valid_ends:
        best_end_idx = min(valid_ends, key=lambda idx: abs(words[idx].end - raw_end))
        best_end = words[best_end_idx].end + 0.3
    else:
        word_ends = [idx for idx in range(len(words)) if words[idx].end >= best_start + min_dur * 0.7]
        if word_ends:
            best_end_idx = min(word_ends, key=lambda idx: abs(words[idx].end - raw_end))
            best_end = words[best_end_idx].end + 0.3
        else:
            best_end = min(source_dur, best_start + min_dur)

    dur = best_end - best_start
    if dur < min_dur:
        best_end = min(source_dur, best_start + min_dur)
    elif dur > max_dur:
        best_end = best_start + max_dur

    best_end = min(source_dur, best_end)
    excerpt_words = [w.word for w in words if w.start >= (best_start - 0.2) and w.end <= (best_end + 0.2)]
    excerpt = " ".join(excerpt_words)
    return float(round(best_start, 2)), float(round(best_end, 2)), excerpt


def _snap_to_words(
    raw_start: float,
    raw_end: float,
    transcript: TranscriptResult,
    source_dur: float,
    min_dur: float = 15.0,
    max_dur: float = 60.0,
) -> Tuple[float, float, str]:
    """Snap start/end to sentence boundaries using Whisper word timestamps."""
    return snap_to_sentence_boundaries(raw_start, raw_end, transcript, source_dur, min_dur=min_dur, max_dur=max_dur)


def propose_transcript_candidates(
    transcript: TranscriptResult,
    llm_client: Any,
    source_id: str,
    source_dur: float,
    cfg: ClipForgeConfig,
    window_s: float = 270.0,
    overlap_s: float = 30.0,
) -> List[CandidateClip]:
    """
    Pass transcript in overlapping ~4.5-min windows to Qwen (text-only, thinking off, JSON).
    Discards any proposal whose verbatim quote is not found in the transcript window.
    """
    if not llm_client or not transcript.segments:
        return []

    from clipforge.llm.schemas import TranscriptProposalsResponse

    proposals: List[CandidateClip] = []
    step = max(60.0, window_s - overlap_s)
    t = 0.0
    p_idx = 1

    while t < max(1.0, source_dur):
        w_end = min(source_dur, t + window_s)
        segs = [s for s in transcript.segments if s.end >= t and s.start <= w_end and s.text.strip()]
        if segs:
            win_text = "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text.strip()}" for s in segs)
            plain_text = " ".join(s.text.strip() for s in segs)
            sys_msg = (
                "You are a gaming clip editor. Given a timestamped transcript window, "
                "propose up to 3 viral short-clip moments (15-60s). For each proposal return JSON "
                '{"proposals": [{"start": float, "end": float, "reason": str, "quote": str}]}. '
                "The quote MUST be copied verbatim from the transcript."
            )
            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": win_text[:6000]},
            ]
            parsed, _ = llm_client.chat_structured(
                messages=messages,
                schema=TranscriptProposalsResponse,
                temperature=0.1,
                max_retries=1,
                prompt_version="transcript_pass_v1",
                mode="text",
            )
            if parsed and parsed.proposals:
                for prop in parsed.proposals:
                    if not verify_quote_in_transcript(prop.quote, plain_text):
                        log.info("Discarding transcript proposal (quote not found): %s", prop.quote)
                        continue
                    s_t, e_t, excerpt = snap_to_sentence_boundaries(
                        prop.start, prop.end, transcript, source_dur, min_dur=15.0, max_dur=60.0
                    )
                    proposals.append(
                        CandidateClip(
                            id=f"tp{p_idx:03d}",
                            source_id=source_id,
                            start=s_t,
                            end=e_t,
                            duration=round(e_t - s_t, 2),
                            peak_score=0.65,
                            peak_second=int((s_t + e_t) / 2),
                            signals_summary={"transcript_proposal": 1.0},
                            transcript_excerpt=excerpt or prop.quote,
                            suggested_type="funny",
                            reason=prop.reason,
                            quote=prop.quote,
                            signal_families=1,
                        )
                    )
                    p_idx += 1
        if w_end >= source_dur:
            break
        t += step

    return proposals


def generate_candidates(
    timeline: SignalsTimeline,
    transcript: TranscriptResult,
    cfg: ClipForgeConfig,
    work_dir: Path,
    video_path: Optional[Path] = None,
    llm_client: Optional[Any] = None,
    requested_clips: int = 4,
) -> List[CandidateClip]:
    """Extract, expand, suppress, and rank candidate clips (over-sampled ~24/hr)."""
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
    # Over-sample: ~24/hr and at least 3x requested clips
    max_candidates = max(3 * requested_clips, int(cfg.candidates.per_hour * hours))

    suppressed_peaks: List[int] = []
    for p in peaks:
        # Check non-max suppression gap
        if any(abs(p - sp) < min_gap for sp in suppressed_peaks):
            continue
        # Cutscene / static menu prefilter
        if is_letterboxed_or_static(video_path, float(p)):
            log.debug("Skipping letterboxed/static candidate at %ds", p)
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
            elif sec_obj.speech_burst > 0.4 or getattr(sec_obj, "hype_density", 0.0) > 0.3:
                s_type = "hype"
            elif sec_obj.audio_energy > 0.5:
                s_type = "suspense"
            else:
                s_type = "funny"

            # Pre-roll window
            preroll = (preroll_min + preroll_max) / 2.0
            target_dur = 28.0 if s_type == "hype" else 24.0
            raw_start = max(0.0, float(p) - preroll)
            raw_end = min(timeline.duration_s, raw_start + target_dur)

            start, end, excerpt = snap_to_sentence_boundaries(
                raw_start, raw_end, transcript, timeline.duration_s, min_dur=15.0, max_dur=60.0
            )

            families = getattr(sec_obj, "signal_families", 0)
            reason = (
                f"Signal peak ({peak_score:.2f}) across {families} family/families: "
                f"audio={sec_obj.audio_energy:.2f}, laugh={sec_obj.laughter_like:.2f}, "
                f"speech={sec_obj.speech_burst:.2f}, chat={sec_obj.chat_velocity:.2f}"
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
                        "hype_density": round(getattr(sec_obj, "hype_density", 0.0), 2),
                    },
                    transcript_excerpt=excerpt,
                    suggested_type=s_type,
                    reason=reason,
                    signal_families=families,
                )
            )
            prog.update(task, advance=1)
            cand_idx += 1
            if len(candidates) >= max_candidates:
                break

    # Optional transcript pass with Qwen and merge
    if llm_client is not None:
        tp_list = propose_transcript_candidates(
            transcript, llm_client, timeline.source_id, timeline.duration_s, cfg
        )
        for tp in tp_list:
            # Merge if not heavily overlapping an existing candidate
            overlaps = any(
                max(0.0, min(tp.end, c.end) - max(tp.start, c.start)) / max(1.0, min(tp.duration, c.duration)) > 0.5
                for c in candidates
            )
            if not overlaps:
                tp.id = f"c{cand_idx:03d}"
                candidates.append(tp)
                cand_idx += 1

    # Sort all candidates descending by peak_score
    candidates.sort(key=lambda c: c.peak_score, reverse=True)

    # Save ALL candidates to work_dir/candidates.json and projects/<name>/candidates.json
    payload = [asdict(c) for c in candidates]
    with open(candidates_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if work_dir.parent.name == "work" and work_dir.parent.parent.exists():
        proj_cands = work_dir.parent.parent / "candidates.json"
        with open(proj_cands, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    log.info("Generated %d candidate clips for %s", len(candidates), timeline.source_id)
    return candidates
