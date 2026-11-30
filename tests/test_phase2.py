"""
Phase 2 acceptance tests.
Acceptance requirements (§16):
- Mock LLM server: invalid JSON then valid JSON recovers within 2 retries
- Permanent invalid JSON triggers deterministic fallback
- Durations always within type range
- Starts/ends always on word boundaries
- Overlapping clips are filtered
- /candidates shows types and scores
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from clipforge.config import load_config
from clipforge.llm.client import LLMClient
from clipforge.llm.mock_server import MockLLMServer
from clipforge.llm.schemas import ClipJudgment, ScoreBreakdown
from clipforge.pipeline.candidates import CandidateClip
from clipforge.pipeline.judge import (
    ClipJudge,
    compute_overall_score,
    deterministic_fallback_judgment,
    filter_overlapping_judgments,
    load_clip_types,
    validate_and_snap_judgment,
)
from clipforge.pipeline.transcribe import SegmentItem, TranscriptResult, WordItem


@pytest.fixture(scope="module")
def mock_server():
    server = MockLLMServer(host="127.0.0.1", port=19085)
    server.start()
    time.sleep(0.1)
    yield server
    server.stop()


class TestJudgingAndSnapping:
    def test_rubric_weights_calculation(self):
        type_defs = load_clip_types()
        scores = ScoreBreakdown(hook=8, standalone=6, payoff=9, boundaries=7)
        # Funny weights: hook 0.3, standalone 0.25, payoff 0.3, boundaries 0.15
        # 8*0.3 + 6*0.25 + 9*0.3 + 7*0.15 = 2.4 + 1.5 + 2.7 + 1.05 = 7.65
        overall = compute_overall_score(scores, "funny", type_defs)
        assert abs(overall - 7.65) < 0.05

    def test_duration_snapping_to_type_range(self):
        type_defs = load_clip_types()
        words = [
            WordItem(word="w1", start=5.0, end=5.5),
            WordItem(word="w2", start=10.0, end=10.5),
            WordItem(word="w3", start=45.0, end=45.5),
        ]
        transcript = TranscriptResult(
            source_id="s_test",
            duration_s=100.0,
            segments=[SegmentItem(id=0, start=5.0, end=45.5, text="w1 w2 w3", words=words)],
        )

        # Hype range is 15-25s. Provide a judgment that is 40s (5s to 45s)
        scores = ScoreBreakdown(hook=8, standalone=8, payoff=8, boundaries=8)
        raw_judgment = ClipJudgment(
            candidate_id="c001",
            type="hype",
            start=5.0,
            end=45.0,
            scores=scores,
            title="Clutch",
            reason="Good play",
        )

        validated = validate_and_snap_judgment(raw_judgment, transcript, 100.0, type_defs)
        assert validated is not None
        assert (validated.end - validated.start) <= 25.0  # Hype max_s is 25
        assert (validated.end - validated.start) >= 15.0  # Hype min_s is 15

    def test_overlap_filtering(self):
        # Clip A: overall 8.0, 10.0s to 30.0s
        # Clip B: overall 6.0, 15.0s to 35.0s (overlaps > 50%)
        # Clip C: overall 7.0, 50.0s to 70.0s (no overlap)
        scores = ScoreBreakdown(hook=8, standalone=8, payoff=8, boundaries=8)
        clip_a = ClipJudgment(
            candidate_id="ca", type="funny", start=10.0, end=30.0, scores=scores, overall=8.0, title="A", reason="R"
        )
        clip_b = ClipJudgment(
            candidate_id="cb", type="funny", start=15.0, end=35.0, scores=scores, overall=6.0, title="B", reason="R"
        )
        clip_c = ClipJudgment(
            candidate_id="cc", type="funny", start=50.0, end=70.0, scores=scores, overall=7.0, title="C", reason="R"
        )

        filtered = filter_overlapping_judgments([clip_a, clip_b, clip_c], max_overlap_pct=0.30)
        ids = [c.candidate_id for c in filtered]
        assert "ca" in ids
        assert "cc" in ids
        assert "cb" not in ids  # Lower-scoring overlapping clip rejected

    def test_permanent_invalid_json_triggers_deterministic_fallback(self, mock_server):
        cfg, _ = load_config(profile_name="laptop_cpu")
        client = LLMClient(mock_server.base_url, timeout_s=5)
        judge = ClipJudge(cfg, client)

        # Queue 4 invalid JSON answers
        for _ in range(4):
            mock_server.queue_invalid_json()

        cand = CandidateClip(
            id="c_fail",
            source_id="s1",
            start=10.0,
            end=30.0,
            duration=20.0,
            peak_score=0.85,
            peak_second=18,
            signals_summary={},
            transcript_excerpt="test words",
            suggested_type="funny",
        )
        transcript = TranscriptResult(
            source_id="s1",
            duration_s=60.0,
            segments=[],
        )

        # Must fall back gracefully without crashing
        res = judge.judge_candidate(cand, transcript, 60.0)
        assert res is not None
        assert res.candidate_id == "c_fail"
        assert res.overall > 0.0

    def test_mock_llm_valid_judgment_recovery(self, mock_server):
        mock_server.clear()
        cfg, _ = load_config(profile_name="laptop_cpu")
        client = LLMClient(mock_server.base_url, timeout_s=5)
        judge = ClipJudge(cfg, client)

        # 1 invalid JSON, followed by 1 valid ClipJudgment
        mock_server.queue_invalid_json()
        mock_server.queue_text(json.dumps({
            "candidate_id": "c005",
            "type": "hype",
            "start": 12.0,
            "end": 32.0,
            "scores": {"hook": 9, "standalone": 7, "payoff": 8, "boundaries": 7},
            "overall": 0,
            "title": "Epic headshot",
            "reason": "Clear setup and clutch payoff",
            "needs_frames": False,
        }))

        cand = CandidateClip(
            id="c005",
            source_id="s1",
            start=12.0,
            end=32.0,
            duration=20.0,
            peak_score=0.9,
            peak_second=20,
            signals_summary={},
            transcript_excerpt="headshot!",
            suggested_type="hype",
        )
        words = [
            WordItem(word="headshot", start=12.0, end=13.0),
            WordItem(word="unbelievable", start=30.0, end=31.0),
        ]
        transcript = TranscriptResult(source_id="s1", duration_s=100.0, segments=[SegmentItem(id=0, start=12.0, end=31.0, text="headshot unbelievable", words=words)])

        res = judge.judge_candidate(cand, transcript, 100.0)
        assert res is not None
        assert res.title == "Epic headshot"
        assert res.type == "hype"
        assert res.overall >= 7.0
