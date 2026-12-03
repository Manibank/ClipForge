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
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from clipforge.config import ClipForgeConfig, ROOT, resolve
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.llm.client import LLMClient, json_schema_response_format
from clipforge.llm.schemas import ClipJudgment, ContextCheck, ScoreBreakdown, VisionJudgment
from clipforge.pipeline.candidates import (
    CandidateClip,
    snap_to_sentence_boundaries,
    verify_quote_in_transcript,
)
from clipforge.pipeline.transcribe import TranscriptResult, format_seconds_mmss, is_punct_only

log = get_logger("pipeline.judge")


def load_clip_types() -> Dict[str, Any]:
    types_path = ROOT / "config" / "clip_types.yaml"
    with open(types_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("clip_types", {})


def load_taxonomy() -> Dict[str, Any]:
    path = ROOT / "config" / "prompts" / "taxonomy.yaml"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def render_taxonomy_prompt(taxonomy: Dict[str, Any]) -> str:
    """Compact taxonomy text injected into the judge prompt."""
    lines: List[str] = ["## Emotion / humor taxonomy (choose labels from this list only)"]
    for family, info in (taxonomy.get("emotion_families") or {}).items():
        labels = info.get("labels") or {}
        label_text = ", ".join(f"{k} ({v})" for k, v in labels.items())
        lines.append(f"- {family}: {info.get('definition', '')} Labels: {label_text}")
    humor = taxonomy.get("humor_concepts") or {}
    if humor:
        lines.append("## Humor / content concepts")
        for name, info in humor.items():
            lines.append(f"- {name}: {info.get('definition', '')} e.g. {info.get('examples', [''])[0]}")
    return "\n".join(lines)


def _transcript_text(transcript: TranscriptResult) -> str:
    """Cleaned word-level transcript text used for quoting and judging."""
    words = transcript.words
    parts = []
    for w in words:
        txt = (w.word or "").strip()
        if not txt or is_punct_only(txt):
            continue
        if txt not in parts:
            parts.append(txt)
    return " ".join(parts).strip()


def _window_text(transcript: TranscriptResult, start: float, end: float) -> str:
    parts = [
        seg.text for seg in transcript.segments
        if seg.text and seg.end > start and seg.start < end
    ]
    return " ".join(parts).strip()


CATEGORY_DURATION_MAP: Dict[str, Tuple[float, float, float]] = {
    # category: (target_s, min_s, max_s) — all within global 15-60s
    "quick_reaction": (18.0, 15.0, 22.0),
    "action_clutch": (28.0, 22.0, 35.0),
    "funny_setup": (38.0, 30.0, 45.0),
    "story_explain": (52.0, 42.0, 60.0),
}


def plan_clip_duration(category: Optional[str], variation: float = 0.0) -> Tuple[float, float, float]:
    """
    Map clip category to (target_s, min_s, max_s) in 15-60s with ~+-10% variation.
    """
    target, lo, hi = CATEGORY_DURATION_MAP.get(category or "", (28.0, 15.0, 60.0))
    clamped_var = max(-0.10, min(0.10, variation))
    varied = max(15.0, min(60.0, target * (1.0 + clamped_var)))
    return round(varied, 2), max(15.0, lo), min(60.0, hi)


def compute_overall_score(
    scores: ScoreBreakdown,
    clip_type: str,
    type_defs: Dict[str, Any],
    signal_families: int = 0,
) -> float:
    """
    Compute judge_total = weighted(hook 0.30, payoff 0.25, standalone 0.15, emotion 0.15, shareability 0.15)
    plus a small bonus when 2+ independent signal families agree.
    Falls back to clip_types.yaml rubric weights when emotion/shareability are not provided.
    """
    if scores.emotion is not None or scores.shareability is not None:
        emo = scores.emotion if scores.emotion is not None else 5
        share = scores.shareability if scores.shareability is not None else 5
        val = (
            scores.hook * 0.30
            + scores.payoff * 0.25
            + scores.standalone * 0.15
            + emo * 0.15
            + share * 0.15
        )
    else:
        t_info = type_defs.get(clip_type, {})
        weights = t_info.get("weights", {"hook": 0.3, "standalone": 0.25, "payoff": 0.3, "boundaries": 0.15})
        val = (
            scores.hook * weights.get("hook", 0.3)
            + scores.standalone * weights.get("standalone", 0.25)
            + scores.payoff * weights.get("payoff", 0.3)
            + scores.boundaries * weights.get("boundaries", 0.15)
        )
    agreement_bonus = min(0.5, 0.25 * max(0, signal_families - 1))
    return round(min(10.0, float(val) + agreement_bonus), 2)


def neutral_fallback_judgment(
    candidate: CandidateClip,
    type_defs: Dict[str, Any],
) -> ClipJudgment:
    """Neutral 5s fallback when LLM returns invalid JSON after retry; flagged with fallback=True."""
    clip_type = candidate.suggested_type if candidate.suggested_type in type_defs else "funny"
    scores = ScoreBreakdown(hook=5, standalone=5, payoff=5, emotion=5, shareability=5, boundaries=5)
    overall = compute_overall_score(scores, clip_type, type_defs, signal_families=getattr(candidate, "signal_families", 0))
    return ClipJudgment(
        candidate_id=candidate.id,
        type=clip_type,  # type: ignore
        clip_category="action_clutch",
        start=candidate.start,
        end=candidate.end,
        scores=scores,
        overall=overall,
        title=f"{clip_type.capitalize()} moment @ {format_seconds_mmss(candidate.start)}",
        reason=f"Neutral fallback (invalid LLM JSON); transcript: {candidate.transcript_excerpt[:80]}",
        needs_frames=False,
        fallback=True,
    )


def deterministic_fallback_judgment(
    candidate: CandidateClip,
    type_defs: Dict[str, Any],
) -> ClipJudgment:
    """Deterministic fallback when LLM is unavailable."""
    clip_type = candidate.suggested_type
    if clip_type not in type_defs:
        clip_type = "funny"

    # Scale peak_score (0..1) to integer 0..10
    base_val = max(1, min(9, int(candidate.peak_score * 10)))
    scores = ScoreBreakdown(
        hook=min(10, base_val + 1),
        standalone=base_val,
        payoff=min(10, base_val + 2),
        emotion=base_val,
        shareability=base_val,
        boundaries=max(5, base_val),
    )
    overall = compute_overall_score(scores, clip_type, type_defs, signal_families=getattr(candidate, "signal_families", 0))
    return ClipJudgment(
        candidate_id=candidate.id,
        type=clip_type,  # type: ignore
        start=candidate.start,
        end=candidate.end,
        scores=scores,
        overall=overall,
        title=f"{clip_type.capitalize()} moment @ {format_seconds_mmss(candidate.start)}",
        reason=f"Selected by signal energy burst (peak score {candidate.peak_score:.2f}).",
        needs_frames=False,
    )


def validate_and_snap_judgment(
    judgment: ClipJudgment,
    transcript: TranscriptResult,
    source_duration_s: float,
    type_defs: Dict[str, Any],
    min_overall: Optional[float] = None,
    signal_families: int = 0,
) -> Optional[ClipJudgment]:
    """
    Apply deterministic validation and sentence-boundary snapping rules:
    - type must exist in clip_types.yaml
    - snap start/end to sentence boundaries using Whisper word timestamps
    - duration respects planner category (15-60s) without hard-coded 15-30s truncation
    - recompute overall from rubric weights + agreement bonus
    - reject when overall < min_overall (caller keeps the real score when rejecting)
    """
    clip_type = judgment.type
    if clip_type not in type_defs:
        log.warning("Invalid clip type: %s", clip_type)
        return None

    t_info = type_defs[clip_type]
    if judgment.clip_category:
        _, min_s, max_s = plan_clip_duration(judgment.clip_category)
    else:
        min_s = float(t_info.get("min_s", 15.0))
        max_s = float(t_info.get("max_s", 60.0))

    start = max(0.0, judgment.start)
    end = min(source_duration_s, judgment.end)
    start, end, _ = snap_to_sentence_boundaries(
        start, end, transcript, source_duration_s, min_dur=min_s, max_dur=max_s
    )

    judgment.start = round(start, 2)
    judgment.end = round(end, 2)
    judgment.overall = compute_overall_score(
        judgment.scores, clip_type, type_defs, signal_families=signal_families
    )

    min_overall = float(min_overall if min_overall is not None else t_info.get("min_overall", 5.0))
    if judgment.overall < min_overall and not judgment.fallback:
        log.info("Clip %s rejected: overall %.1f < min %.1f", judgment.candidate_id, judgment.overall, min_overall)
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


FEW_SHOT_EXAMPLES = """
## Few-Shot Calibration Examples
Example 1 (GREAT, overall ~9):
- Transcript: "Wait he's one-shot behind the box—NO WAY! Collateral through smoke! Clip that!"
- JSON: {"candidate_id":"ex1","type":"hype","clip_category":"action_clutch","start":10.0,"end":36.0,"scores":{"hook":9,"payoff":10,"standalone":9,"emotion":9,"shareability":9,"boundaries":9},"title":"Collateral through smoke","reason":"Transcript builds tension ('one-shot behind the box') to an explosive payoff ('Collateral through smoke!')."}

Example 2 (MEDIOCRE, overall ~5):
- Transcript: "Okay let's loot this building and maybe rotate east. Oh nice, a level two vest."
- JSON: {"candidate_id":"ex2","type":"funny","clip_category":"quick_reaction","start":40.0,"end":58.0,"scores":{"hook":5,"payoff":5,"standalone":6,"emotion":4,"shareability":4,"boundaries":6},"title":"Looting level two vest","reason":"Transcript shows routine looting ('loot this building') with mild payoff and low emotional stakes."}

Example 3 (BAD, overall ~2):
- Transcript: "Hold on my settings menu is lagging... yeah let me change my sensitivity."
- JSON: {"candidate_id":"ex3","type":"tutorial","clip_category":"quick_reaction","start":70.0,"end":85.0,"scores":{"hook":2,"payoff":2,"standalone":2,"emotion":2,"shareability":1,"boundaries":5},"title":"Menu settings tweak","reason":"Transcript is menu housekeeping ('settings menu is lagging') with no hook or payoff."}
"""


CONTEXT_GATE_PROMPT = """You are ClipForge's context gate. Decide whether a short vertical clip
makes sense on its own to a viewer who saw NOTHING before the clip.

Return a ContextCheck JSON object:
- complete: true only if the clip has enough setup and ends on a finished thought
- missing_setup: one short sentence describing what is missing (empty if complete)
- extend_start_s / extend_end_s: seconds to extend to recover missing setup/payoff (0 if complete)
- confidence: 0.0-1.0

Never accept a clip that starts or ends mid-sentence. Do not add clip ideas; only judge context.
"""


CONTEXT_GATE_LENIENT = (
    "\n\nRULES FOR LIVE-STREAM CLIPS: Missing background story is acceptable and must NOT make a clip incomplete. "
    "Set complete=true when a viewer can understand the main moment (the joke, reaction, fight or payoff) from the clip itself. "
    "Set complete=false ONLY if the clip starts with an unfinished sentence fragment, or the key line or punchline is cut off before it finishes. "
    "If the end is cut off, set extend_end_s (at most 6) and extend_start_s=0. "
    "If the start is a fragment, set extend_start_s (at most 4) and extend_end_s=0. "
    "Never ask for more setup just because earlier events are unknown."
)


def context_gate_judgment(
    judgment: ClipJudgment,
    transcript: TranscriptResult,
    source_dur: float,
    llm_client: Optional[LLMClient],
    cfg: ClipForgeConfig,
    type_defs: Dict[str, Any],
) -> Optional[ClipJudgment]:
    """
    Context gate: decide whether the clip stands alone, extending at most twice.

    - Gate only judges setup/payoff completeness; boundaries are already sentence-aligned.
    - On missing setup, extend start backwards (capped) to the nearest earlier boundary, snap,
      verify the window actually changed and is still within the 15-60s planner range.
    - After exhausting attempts the clip is marked gate_failed and dropped (not rendered).
    """
    if llm_client is None or judgment.fallback:
        return judgment
    if not transcript.segments and not transcript.words:
        return judgment

    window = max(5.0, float(getattr(cfg.judge, "context_window_s", 20.0)))
    max_loops = max(0, int(getattr(cfg.judge, "context_max_loops", 2)))
    extend_cap_s = 12.0
    start, end = float(judgment.start), float(judgment.end)
    if judgment.clip_category:
        _, min_s, max_s = plan_clip_duration(judgment.clip_category)
    else:
        t_info = type_defs.get(judgment.type, {})
        min_s = float(t_info.get("min_s", 15.0))
        max_s = float(t_info.get("max_s", 60.0))

    for attempt in range(max_loops + 1):
        clip_text = _window_text(transcript, start, end)
        before = _window_text(transcript, max(0.0, start - window), start)
        after = _window_text(transcript, end, min(source_dur, end + window))
        user_msg = (
            f"Clip window: {start:.1f}s - {end:.1f}s ({end - start:.1f}s)\n"
            f"Transcript before (last {window:.0f}s):\n{before or '(none)'}\n\n"
            f"Clip transcript:\n{clip_text or '(no speech)'}\n\n"
            f"Transcript after (next {window:.0f}s):\n{after or '(none)'}\n"
        )
        parsed, _ = llm_client.chat_structured(
            messages=[
                {"role": "system", "content": CONTEXT_GATE_PROMPT + CONTEXT_GATE_LENIENT},
                {"role": "user", "content": user_msg},
            ],
            schema=ContextCheck,
            temperature=0.1,
            max_retries=1,
            prompt_version="context_gate_v1",
            mode="text",
            response_format=json_schema_response_format(ContextCheck),
            max_tokens=350,
        )
        if parsed is None:
            # LLM failure must not silently delete good clips.
            log.warning("Context gate failed for %s; keeping clip", judgment.candidate_id)
            break

        log.info(
            "Context gate %s attempt %d: complete=%s missing=%r extend=(%.1f, %.1f) conf=%.2f raw=%s",
            judgment.candidate_id, attempt + 1, parsed.complete, parsed.missing_setup,
            parsed.extend_start_s, parsed.extend_end_s, parsed.confidence,
            parsed.model_dump_json(),
        )
        if parsed.complete:
            judgment.start = round(max(0.0, start), 2)
            judgment.end = round(min(source_dur, end), 2)
            return judgment

        if float(parsed.extend_start_s) > 0.0 and float(parsed.extend_end_s) <= 0.0:
            # Only background is missing: normal for live-stream clips. Keep the clip,
            # nudge the start back a little and re-snap, but do not fail it.
            ns = max(0.0, start - min(float(parsed.extend_start_s), 4.0))
            ns, ne, _ = snap_to_sentence_boundaries(ns, end, transcript, source_dur, min_dur=min_s, max_dur=max_s)
            judgment.start = round(max(0.0, ns), 2)
            judgment.end = round(min(source_dur, ne), 2)
            log.info("Context gate %s: only background missing, accepting clip", judgment.candidate_id)
            return judgment

        new_start = max(0.0, start - min(max(0.0, float(parsed.extend_start_s)), extend_cap_s))
        new_end = min(source_dur, end + max(0.0, float(parsed.extend_end_s)))
        new_start, new_end, _ = snap_to_sentence_boundaries(
            new_start, new_end, transcript, source_dur, min_dur=min_s, max_dur=max_s
        )
        new_start = max(0.0, min(new_start, new_end - min_s))
        new_end = min(source_dur, max(new_end, new_start + min_s), new_start + max_s)
        changed = abs(new_start - start) >= 0.05 or abs(new_end - end) >= 0.05
        if not changed:
            break
        start, end = new_start, new_end

    # Exhausted the (max 2) extension attempts without a standalone-feeling clip.
    judgment.gate_failed = True
    log.info("Context gate could not make %s standalone; marking clip as gate_failed", judgment.candidate_id)
    return None


class ClipJudge:
    def __init__(self, cfg: ClipForgeConfig, llm_client: Optional[LLMClient] = None) -> None:
        self.cfg = cfg
        self.llm_client = llm_client
        self.type_defs = load_clip_types()
        self.min_score = float(getattr(cfg.judge, "min_score", None) or getattr(cfg.judge, "min_overall", None) or 5.0)
        self.last_judge_avg_latency_ms: float = 0.0
        self.last_judged_all: List[ClipJudgment] = []

    def judge_candidate(
        self,
        candidate: CandidateClip,
        transcript: TranscriptResult,
        source_dur: float,
    ) -> ClipJudgment:
        """Judge a single candidate using LLM (temperature 0.1, few-shot, neutral 5s fallback)."""
        families = getattr(candidate, "signal_families", 0)
        if not self.llm_client:
            raw_judgment = deterministic_fallback_judgment(candidate, self.type_defs)
        else:
            prompt_file = ROOT / "config" / "prompts" / "judge_v1.md"
            sys_prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else "You are ClipForge judge."
            taxonomy = load_taxonomy()
            if taxonomy:
                sys_prompt += "\n" + render_taxonomy_prompt(taxonomy)
            try:
                from clipforge.pipeline.taste import format_similar_examples
                similar = format_similar_examples(self.cfg, candidate.transcript_excerpt, limit=3)
                if similar:
                    sys_prompt += "\n" + similar
            except Exception as e:  # taste data must never break judging
                log.debug("Taste examples unavailable: %s", e)
            sys_prompt += (
                "\n" + FEW_SHOT_EXAMPLES +
                "\nClassify clip_category as one of: quick_reaction, action_clutch, funny_setup, story_explain. "
                "Choose primary_emotion from the taxonomy family names and emotion_label from that family's labels. "
                "Choose humor_type from the humor concepts when one fits, otherwise null. "
                "Set intensity 1-10. Set punchline_quote to a short VERBATIM quote copied from the transcript "
                "(the payoff line); never paraphrase. "
                "Your reason MUST reference specific words from the transcript."
            )

            user_msg = (
                f"Candidate ID: {candidate.id}\n"
                f"Time window: {candidate.start:.1f}s to {candidate.end:.1f}s (duration {candidate.duration:.1f}s)\n"
                f"Peak second: {candidate.peak_second}s (score: {candidate.peak_score:.2f}, signal_families: {families})\n"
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
                temperature=0.1,
                max_retries=1,
                prompt_version="judge_v1",
                mode="text",
                response_format=json_schema_response_format(ClipJudgment),
                max_tokens=350,
            )

            if parsed is None:
                log.warning("LLM structured output invalid after retry for %s; falling back to neutral 5s", candidate.id)
                raw_judgment = neutral_fallback_judgment(candidate, self.type_defs)
            else:
                full_text = _transcript_text(transcript)
                quote = (parsed.punchline_quote or "").strip()
                if quote and full_text and not verify_quote_in_transcript(quote, full_text):
                    log.warning(
                        "Discarding candidate %s: punchline quote is not in the transcript: %r",
                        candidate.id, quote,
                    )
                    return None
                raw_judgment = parsed

                # Extract hook_text: max 8 words from the transcript payoff/early region
                hook_words: List[str] = []
                if raw_judgment and raw_judgment.hook_text == "":
                    # Try to find engaging words from the transcript excerpt
                    excerpt = candidate.transcript_excerpt or ""
                    # Take the first few words that appear early in the clip
                    # Whisper tokens may be dirty; use clean_words logic conceptually
                    # Simple approach: take first 8 non-punct words from the excerpt
                    import re
                    tokens = re.findall(r"\b[a-zA-Z']+\b", excerpt.lower())
                    hook_words = tokens[:8]
                raw_judgment.hook_text = " ".join(hook_words).capitalize()[:56]

        validated = validate_and_snap_judgment(
            raw_judgment, transcript, source_dur, self.type_defs, signal_families=families, min_overall=self.min_score
        )
        if validated is not None:
            return validated
        if raw_judgment is not None and not raw_judgment.fallback:
            # LLM judged, but the clip failed deterministic validation (rejected / invalid type):
            # keep the real judged score; the caller filters by status.
            return raw_judgment
        return neutral_fallback_judgment(candidate, self.type_defs)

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
            judged_all = [ClipJudgment(**j) for j in data]
            self.last_judged_all = list(judged_all)
            return judged_all

        from clipforge.pipeline.timings import HeartbeatMonitor, make_rich_progress

        # Performance guard: only the top signal candidates reach the 4B model.
        max_judge = max(1, int(getattr(self.cfg.judge, "max_judge", 16)))
        work_candidates = sorted(candidates, key=lambda c: c.peak_score, reverse=True)[:max_judge]

        judged: List[ClipJudgment] = []
        total = len(work_candidates)
        judge_latencies: List[float] = []
        with make_rich_progress() as prog, HeartbeatMonitor("LLM judging", "Qwen") as hb:
            task = prog.add_task(f"Judging candidates (0/{total})", total=max(1, total))
            for idx, c in enumerate(work_candidates, start=1):
                hb.touch(f"Qwen judging {c.id} ({idx}/{total})")
                t_judge = time.monotonic()
                j = self.judge_candidate(c, transcript, source_dur)
                judge_latencies.append(time.monotonic() - t_judge)
                if j is not None:
                    judged.append(j)
                prog.update(task, advance=1, description=f"Judging candidates ({idx}/{total})")
                hb.touch()

        # Context gate only the best few, never the long tail.
        gate_top_k = max(0, int(getattr(self.cfg.judge, "context_gate_top_k", 8)))
        ranked = sorted(judged, key=lambda x: x.overall, reverse=True)
        gated: List[ClipJudgment] = []
        with make_rich_progress() as prog, HeartbeatMonitor("Context gate", "Qwen") as hb:
            gt = prog.add_task("Context gate", total=max(1, min(gate_top_k, len(ranked))))
            for idx, j in enumerate(ranked):
                if idx < gate_top_k:
                    hb.touch(f"Context gate {j.candidate_id} ({idx + 1}/{gate_top_k})")
                    g = context_gate_judgment(
                        j, transcript, source_dur, self.llm_client, self.cfg, self.type_defs
                    )
                    if g is not None:
                        gated.append(g)
                    else:
                        # Keep the judged clip flagged gate_failed for /candidates --all review.
                        gated.append(j)
                    prog.update(gt, advance=1)
                else:
                    gated.append(j)
                hb.touch()

        # Run frame vision only on the top ~8 (cfg.judge.frame_top_k) candidates, never all
        top_k = max(1, min(8, int(getattr(self.cfg.judge, "frame_top_k", 8))))
        top_ids = {j.candidate_id for j in sorted(gated, key=lambda x: x.overall, reverse=True)[:top_k]}
        for j in gated:
            j.needs_frames = j.candidate_id in top_ids

        filtered = filter_overlapping_judgments(gated, max_overlap_pct=self.cfg.judge.overlap_reject_pct)

        # Accepted = kept by the deterministic min_score gate (fallback judgments always pass).
        accepted: List[ClipJudgment] = []
        for j in filtered:
            if j.gate_failed:
                continue
            if j.fallback:
                accepted.append(j)
                continue
            if j.overall is None or float(j.overall) >= self.min_score:
                accepted.append(j)
            else:
                log.info(
                    "Dropping judged clip %s: overall %.2f < min_score %.1f",
                    j.candidate_id, float(j.overall), self.min_score,
                )

        self.last_judged_all = list(filtered)

        with open(judgments_json, "w", encoding="utf-8") as f:
            json.dump([j.model_dump() for j in accepted], f, indent=2)

        if judge_latencies:
            avg_ms = (sum(judge_latencies) / len(judge_latencies)) * 1000.0
            self.last_judge_avg_latency_ms = avg_ms
            log.info("Average judge latency: %.0f ms across %d judged clips", avg_ms, len(judge_latencies))

        log.info(
            "Judging complete: %d clips accepted from %d judged (%d candidates, %d gated)",
            len(accepted), len(judged), len(candidates), len(ranked[:gate_top_k]),
        )
        return accepted
