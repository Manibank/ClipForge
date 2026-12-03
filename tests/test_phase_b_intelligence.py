"""
Phase B tests: taxonomy, emotion/humor judge labels, quote verification,
context gate, taste memory and calibration.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from clipforge.config import load_config
from clipforge.llm.schemas import ClipJudgment, ContextCheck, ScoreBreakdown
from clipforge.pipeline.candidates import CandidateClip
from clipforge.pipeline.judge import (
    ClipJudge,
    context_gate_judgment,
    load_clip_types,
    load_taxonomy,
    render_taxonomy_prompt,
)
from clipforge.pipeline.taste import calibrate, format_similar_examples, record_label
from clipforge.pipeline.transcribe import SegmentItem, TranscriptResult, WordItem


def _candidate(quote_text: str = "collateral through smoke") -> CandidateClip:
    return CandidateClip(
        id="c001", source_id="s1", start=18.0, end=38.0, duration=20.0,
        peak_score=0.9, peak_second=25, signals_summary={"audio_energy": 0.7},
        transcript_excerpt=quote_text, suggested_type="hype", signal_families=2,
    )


def _transcript() -> TranscriptResult:
    text = "wait he is one shot behind the box collateral through smoke clip that"
    words = []
    for i, w in enumerate(text.split()):
        words.append(WordItem(w, float(i * 6), float(i * 6) + 5.5))
    return TranscriptResult(
        source_id="s1", duration_s=80.0,
        segments=[SegmentItem(id=0, start=0.0, end=40.0, text=text, words=words)],
    )


def _judgment(quote: str = "collateral through smoke") -> ClipJudgment:
    return ClipJudgment(
        candidate_id="c001", type="hype", clip_category="action_clutch",
        start=18.0, end=38.0,
        scores=ScoreBreakdown(hook=9, payoff=9, standalone=8, emotion=9, shareability=8),
        title="Collateral", reason="Payoff at 'collateral through smoke'.",
        primary_emotion="joy", emotion_label="elated", intensity=9, humor_type="clutch",
        punchline_quote=quote,
    )


class _FakeClient:
    def __init__(self, judgment=None, context_results=None):
        self.judgment = judgment
        self.context_results = list(context_results or [])

    def chat_structured(self, messages, schema, **kwargs):
        if schema is ClipJudgment:
            return self.judgment, 0
        if schema is ContextCheck:
            return self.context_results.pop(0), 0
        return None, 0


def test_taxonomy_loads_all_families_and_humor_types():
    tax = load_taxonomy()
    families = tax["emotion_families"]
    for required in ("joy", "sadness", "anger", "fear", "surprise", "disgust", "social_self_conscious"):
        assert required in families
        assert families[required]["definition"]
        assert families[required]["examples"]
        assert families[required]["labels"]
    assert "joyful" in families["joy"]["labels"]
    for required in ("humor", "dark_humor", "cringe", "sarcasm", "rage_quit", "clutch", "fail",
                     "wholesome", "hot_take", "storytime", "jumpscare", "wtf_moment"):
        assert required in tax["humor_concepts"]
    prompt = render_taxonomy_prompt(tax)
    assert "joy" in prompt and "clutch" in prompt


def test_judge_keeps_verbatim_quote_and_emotion_labels():
    cfg, _ = load_config("laptop_cpu")
    judge = ClipJudge(cfg, _FakeClient(_judgment()))
    res = judge.judge_candidate(_candidate(), _transcript(), 80.0)
    assert res is not None
    assert res.primary_emotion == "joy"
    assert res.emotion_label == "elated"
    assert res.humor_type == "clutch"
    assert res.punchline_quote == "collateral through smoke"


def test_judge_discards_hallucinated_quote():
    cfg, _ = load_config("laptop_cpu")
    judge = ClipJudge(cfg, _FakeClient(_judgment("an entirely invented punchline")))
    assert judge.judge_candidate(_candidate(), _transcript(), 80.0) is None


def test_context_gate_extends_then_accepts():
    cfg, _ = load_config("laptop_cpu")
    first = ContextCheck(complete=False, missing_setup="needs setup", extend_start_s=6.0, extend_end_s=4.0)
    second = ContextCheck(complete=True, confidence=0.9)
    gated = context_gate_judgment(
        _judgment(), _transcript(), 80.0, _FakeClient(context_results=[first, second]),
        cfg, load_clip_types(),
    )
    assert gated is not None
    assert gated.start < 18.0
    assert gated.end > 38.0


def test_context_gate_drops_clip_after_two_failed_loops():
    cfg, _ = load_config("laptop_cpu")
    stuck = ContextCheck(complete=False, missing_setup="still mid-thought", extend_start_s=0.0, extend_end_s=0.0)
    client = _FakeClient(context_results=[stuck, stuck, stuck])
    gated = context_gate_judgment(
        _judgment(), _transcript(), 80.0, client, cfg, load_clip_types(),
    )
    assert gated is None


def test_taste_memory_and_similar_examples(tmp_path):
    cfg, _ = load_config("laptop_cpu")
    cfg.paths.cache = str(tmp_path / "cache")
    project = tmp_path / "proj"

    record_label(cfg, project, "c1", "9", transcript="insane clutch headshot through smoke",
                 primary_emotion="joy", humor_type="clutch", scores_summary={"audio_energy": 0.8})
    record_label(cfg, project, "c2", "2", transcript="menu settings and looting a building",
                 primary_emotion="sadness", humor_type="fail", scores_summary={"audio_energy": 0.2})

    assert (project / "clip-labels.csv").exists()
    text = format_similar_examples(cfg, "clutch headshot through smoke", limit=2)
    assert "creator's past ratings" in text
    assert "clutch" in text

    # Re-labelling the same clip must not duplicate CSV rows.
    record_label(cfg, project, "c1", "10", transcript="insane clutch headshot", humor_type="clutch")
    import csv
    rows = list(csv.DictReader((project / "clip-labels.csv").open("r", encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["rating"] == "10"


def test_calibration_requires_20_ratings_and_fits(tmp_path):
    cfg, _ = load_config("laptop_cpu")
    cfg.paths.cache = str(tmp_path / "cache")
    project = tmp_path / "proj"
    (project / "work" / "s1").mkdir(parents=True)

    for i in range(19):
        record_label(cfg, project, f"c{i}", str((i % 10) + 1),
                     transcript=f"clip {i}", scores_summary={"audio_energy": i / 20})
    assert calibrate(project, cfg)["ok"] is False

    record_label(cfg, project, "c19", "8", transcript="clip 19", scores_summary={"audio_energy": 0.9})
    result = calibrate(project, cfg)
    assert result["ok"] is True
    assert result["n"] == 20
    assert (Path(__file__).resolve().parents[1] / "config" / "calibration.json").exists()
    assert "corr_before" in result and "corr_after" in result
