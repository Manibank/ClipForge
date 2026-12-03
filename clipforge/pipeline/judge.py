"""
Phase 2 Judging:
- Loads clip_types.yaml for rubric weights and duration ranges
- Pass 1: Transcript-first judging via LLM with structured output & repair loop
- Pass 2: Optional frame extraction for vision judging
- Snapping and deterministic validation:
  - type in clip_types.yaml
  - duration clamped to type min/max
  - snap to nearest word boundaries
  - 30% overlap suppression with higher-scored clip
  - minimum overall score threshold
- Deterministic fallback on LLM failure: signal score + type heuristic
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from clipforge.config import ClipForgeConfig, ROOT, resolve
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.llm.client import LLMClient
from clipforge.llm.schemas import ClipJudgment, ScoreBreakdown, VisionJudgment
from clipforge.pipeline.candidates import CandidateClip
from clipforge.pipeline.transcribe import TranscriptResult

log = get_logger("pipeline.judge")


def load_clip_types() -> Dict[str, Any]:
    types_path = ROOT / "config" / "clip_types.yaml"
    with open(types_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("clip_types", {})


def compute_overall_score(scores: ScoreBreakdown, clip_type: str, type_defs: Dict[str, Any]) -> float:
    """Compute overall score (0..10) strictly using Python rubric weights."""
    t_info = type_defs.get(clip_type, {})
    weights = t_info.get("weights", {"hook": 0.3, "standalone": 0.25, "payoff": 0.3, "boundaries": 0.15})
    val = (
        scores.hook * weights.get("hook", 0.3)
        + scores.standalone * weights.get("standalone", 0.25)
        + scores.payoff * weights.get("payoff", 0.3)
        + scores.boundaries * weights.get("boundaries", 0.15)
    )
    return round(float(val), 2)


def deterministic_fallback_judgment(
    candidate: CandidateClip,
    type_defs: Dict[str, Any],
) -> ClipJudgment:
    """Deterministic fallback when LLM fails or is unavailable."""
    clip_type = candidate.suggested_type
    if clip_type not in type_defs:
        clip_type = "funny"

    # Scale peak_score (0..1) to integer 0..10
    base_val = max(1, min(9, int(candidate.peak_score * 10)))
    scores = ScoreBreakdown(
        hook=min(10, base_val + 1),
        standalone=base_val,
        payoff=min(10, base_val + 2),
        boundaries=max(5, base_val),
    )
    overall = compute_overall_score(scores, clip_type, type_defs)
    return ClipJudgment(
        candidate_id=candidate.id,
        type=clip_type,
        start=candidate.start,
        end=candidate.end,
        scores=scores,
        overall=overall,
        title=f"{clip_type.capitalize()} moment @ {int(candidate.start)}s",
        reason=f"Selected by signal energy burst (peak score {candidate.peak_score:.2f}).",
        needs_frames=False,
    )


def validate_and_snap_judgment(
    judgment: ClipJudgment,
    transcript: TranscriptResult,
    source_duration_s: float,
    type_defs: Dict[str, Any],
) -> Optional[ClipJudgment]:
    """
    Apply deterministic validation and snapping rules:
    - type must exist in clip_types.yaml
    - start/end inside source
    - snap to word boundaries
    - duration clamped to type min/max
    - recompute overall from rubric weights
    """
    clip_type = judgment.type
    if clip_type not in type_defs:
        log.warning("Invalid clip type: %s", clip_type)
        return None

    t_info = type_defs[clip_type]
    min_s = float(t_info.get("min_s", 15.0))
    max_s = float(t_info.get("max_s", 60.0))
    tail_s = float(t_info.get("tail_s", 1.0))

    words = transcript.words
    start = max(0.0, judgment.start)
    end = min(source_duration_s, judgment.end)

    if words:
        # Snap start to nearest word start
        best_w_start = min(words, key=lambda w: abs(w.start - start)).start
        # Snap end to nearest word end + tail_s
        best_w_end = min(words, key=lambda w: abs(w.end - end)).end + tail_s
        start = max(0.0, best_w_start)
        end = min(source_duration_s, best_w_end)

    dur = end - start
    if dur < min_s:
        end = min(source_duration_s, start + min_s)
    elif dur > max_s:
        end = start + max_s

    judgment.start = round(start, 2)
    judgment.end = round(end, 2)
    judgment.overall = compute_overall_score(judgment.scores, clip_type, type_defs)

    min_overall = t_info.get("min_overall", 5)
    if judgment.overall < min_overall:
        log.info("Clip %s rejected: overall %.1f < min %d", judgment.candidate_id, judgment.overall, min_overall)
        return None

    return judgment


def filter_overlapping_judgments(
    judgments: List[ClipJudgment],
    max_overlap_pct: float = 0.30,
) -> List[ClipJudgment]:
    """Filter out lower-scored clips that overlap > 30% with a higher-scored clip."""
    sorted_judgments = sorted(judgments, key=lambda j: j.overall, reverse=True)
    kept: List[ClipJudgment] = []

    for cand in sorted_judgments:
        overlap_found = False
        cand_dur = cand.end - cand.start
        if cand_dur <= 0:
            continue

        for existing in kept:
            ex_dur = existing.end - existing.start
            # Calculate intersection
            inter_start = max(cand.start, existing.start)
            inter_end = min(cand.end, existing.end)
            intersection = max(0.0, inter_end - inter_start)

            if intersection / cand_dur > max_overlap_pct or intersection / ex_dur > max_overlap_pct:
                overlap_found = True
                break

        if not overlap_found:
            kept.append(cand)

    return sorted(kept, key=lambda j: j.start)


class ClipJudge:
    def __init__(self, cfg: ClipForgeConfig, llm_client: Optional[LLMClient] = None) -> None:
        self.cfg = cfg
        self.llm_client = llm_client
        self.type_defs = load_clip_types()

    def judge_candidate(
        self,
        candidate: CandidateClip,
        transcript: TranscriptResult,
        source_dur: float,
    ) -> ClipJudgment:
        """Judge a single candidate using LLM (with fallback)."""
        if not self.llm_client:
            raw_judgment = deterministic_fallback_judgment(candidate, self.type_defs)
        else:
            prompt_file = ROOT / "config" / "prompts" / "judge_v1.md"
            sys_prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else "You are ClipForge judge."

            user_msg = (
                f"Candidate ID: {candidate.id}\n"
                f"Time window: {candidate.start:.1f}s to {candidate.end:.1f}s (duration {candidate.duration:.1f}s)\n"
                f"Peak second: {candidate.peak_second}s (score: {candidate.peak_score:.2f})\n"
                f"Suggested type: {candidate.suggested_type}\n"
                f"Signals breakdown: {json.dumps(candidate.signals_summary)}\n"
                f"Transcript excerpt:\n{candidate.transcript_excerpt}\n"
            )

            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ]

            parsed, _ = self.llm_client.chat_structured(
                messages=messages,
                schema=ClipJudgment,
                temperature=self.cfg.llm.json_temperature,
                max_retries=2,
                prompt_version="judge_v1",
                mode="text",
            )

            if parsed is None:
                log.warning("LLM structured output failed after retries; falling back to deterministic judgment")
                raw_judgment = deterministic_fallback_judgment(candidate, self.type_defs)
            else:
                raw_judgment = parsed

        validated = validate_and_snap_judgment(raw_judgment, transcript, source_dur, self.type_defs)
        return validated or deterministic_fallback_judgment(candidate, self.type_defs)

    def judge_all(
        self,
        candidates: List[CandidateClip],
        transcript: TranscriptResult,
        source_dur: float,
        work_dir: Path,
    ) -> List[ClipJudgment]:
        judgments_json = work_dir / "judgments.json"
        if judgments_json.exists():
            log.info("Loading cached judgments from %s", judgments_json)
            with open(judgments_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [ClipJudgment(**j) for j in data]

        from clipforge.pipeline.timings import HeartbeatMonitor, make_rich_progress

        judged: List[ClipJudgment] = []
        total = len(candidates)
        with make_rich_progress() as prog, HeartbeatMonitor("LLM judging", "Qwen") as hb:
            task = prog.add_task(f"Judging candidates (0/{total})", total=max(1, total))
            for idx, c in enumerate(candidates, start=1):
                hb.touch(f"Qwen judging {c.id} ({idx}/{total})")
                j = self.judge_candidate(c, transcript, source_dur)
                judged.append(j)
                prog.update(task, advance=1, description=f"Judging candidates ({idx}/{total})")
                hb.touch()

        filtered = filter_overlapping_judgments(judged, max_overlap_pct=self.cfg.judge.overlap_reject_pct)

        with open(judgments_json, "w", encoding="utf-8") as f:
            json.dump([j.model_dump() for j in filtered], f, indent=2)

        log.info("Judging complete: %d clips accepted out of %d candidates", len(filtered), len(candidates))
        return filtered
