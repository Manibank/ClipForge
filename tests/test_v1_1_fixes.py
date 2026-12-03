"""
Unit tests for v1.1 fixes (mock LLM, no GPU required).
Covers: URL detection & error mapping, batch skip-and-continue, timing/ETA math,
thinking flag & empty-content retry, chat history trimming, sentence snapping,
duration planner range, quote-verification filter, judge JSON fallback,
render timeout fallback, and /rate clip-labels.csv.
"""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clipforge.config import load_config
from clipforge.edit.models import EditSpec
from clipforge.evalkit.evaluator import append_clip_rating
from clipforge.llm.chat import ChatHistoryManager
from clipforge.llm.client import LLMClient
from clipforge.llm.schemas import ClipJudgment, ScoreBreakdown
from clipforge.pipeline.candidates import (
    CandidateClip,
    propose_transcript_candidates,
    snap_to_sentence_boundaries,
    verify_quote_in_transcript,
)
from clipforge.pipeline.ingest import expand_ingest_targets, is_url, map_ytdlp_error
from clipforge.pipeline.judge import (
    ClipJudge,
    load_clip_types,
    plan_clip_duration,
    validate_and_snap_judgment,
)
from clipforge.pipeline.render import render_clip
from clipforge.pipeline.timings import (
    estimate_stage_s,
    estimate_total_s,
    format_estimate,
    parse_ffmpeg_progress_line,
    record_timing,
)
from clipforge.pipeline.transcribe import SegmentItem, TranscriptResult, WordItem, clean_words, format_seconds_mmss
from clipforge.ui.commands import CommandHandler


def test_url_detection_and_error_mapping():
    assert is_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert is_url("http://twitch.tv/videos/12345")
    assert not is_url("C:\\Videos\\stream.mp4")
    assert not is_url("urls.txt")

    assert "429" in map_ytdlp_error("HTTP Error 429: Too Many Requests")
    assert "CLIPFORGE_COOKIES" in map_ytdlp_error("Sign in to confirm you're not a bot")
    assert "age-restricted" in map_ytdlp_error("Sign in to confirm your age").lower()
    assert "private" in map_ytdlp_error("Private video. Sign in if you've been granted access").lower()
    assert "geo-blocked" in map_ytdlp_error("Video is not available in your country").lower()
    assert "live stream" in map_ytdlp_error("This live event will begin in a few moments").lower()
    assert "unsupported url" in map_ytdlp_error("Unsupported URL: https://example.com").lower()
    assert "Deno" in map_ytdlp_error("Signature extraction failed: missing JS runtime")
    assert "disk full" in map_ytdlp_error("OSError: [Errno 28] No space left on device").lower()
    assert "network" in map_ytdlp_error("URLError: Name or service not known").lower()


def test_batch_ingest_skip_and_continue(tmp_path: Path):
    urls_file = tmp_path / "urls.txt"
    urls_file.write_text(
        "# comment\nhttps://example.com/bad\n\nhttps://example.com/good\n",
        encoding="utf-8",
    )
    targets, copy_src = expand_ingest_targets([str(urls_file), "--copy"])
    assert copy_src is True
    assert targets == ["https://example.com/bad", "https://example.com/good"]

    cfg, _ = load_config("laptop_cpu")
    cfg.paths.projects = str(tmp_path / "projects")
    proj_dir = tmp_path / "projects" / "demo"
    for d in ("sources", "work", "assets", "notes", "clips", "renders", "chat"):
        (proj_dir / d).mkdir(parents=True, exist_ok=True)
    (proj_dir / "project.json").write_text(json.dumps({"name": "demo", "sources": []}), encoding="utf-8")

    handler = CommandHandler(cfg, "laptop_cpu", {"project_name": "demo"})
    fake_meta = MagicMock()
    fake_meta.source_id = "s_good"
    fake_meta.duration_s = 30.0
    fake_meta.video = MagicMock(width=1920, height=1080)

    calls = []

    def fake_ingest(target, copy_source=False):
        calls.append(target)
        if "bad" in str(target):
            raise RuntimeError("Rate limited (HTTP 429)")
        return fake_meta

    with patch("clipforge.pipeline.manager.PipelineManager.ingest", side_effect=fake_ingest):
        handler._cmd_ingest([str(urls_file)])

    assert len(calls) == 2


def test_timing_and_eta_math(tmp_path: Path):
    cfg, _ = load_config("laptop_cpu")
    cfg.paths.cache = str(tmp_path / "cache")

    est = estimate_stage_s(cfg, "laptop_cpu", "transcribe", 120.0)
    assert est > 0
    total = estimate_total_s(cfg, "laptop_cpu", ["transcribe", "signals"], 120.0)
    assert total > est
    assert "Estimated ~" in format_estimate(total)
    assert format_estimate(10.0) == "Estimated ~<1 min"

    record_timing(cfg, "laptop_cpu", "transcribe", 30.0, 60.0)
    est_after = estimate_stage_s(cfg, "laptop_cpu", "transcribe", 60.0)
    assert abs(est_after - 30.0) < 0.1

    assert parse_ffmpeg_progress_line("out_time_us=12500000") == pytest.approx(12.5)
    assert parse_ffmpeg_progress_line("out_time=00:01:05.500000") == pytest.approx(65.5)


def test_thinking_flag_always_sent_and_empty_content_retry():
    client = LLMClient("http://127.0.0.1:18080")
    payloads = []

    def fake_post(payload):
        payloads.append(payload)
        if len(payloads) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": "Let me think deeply...",
                        }
                    }
                ]
            }
        return {"choices": [{"message": {"role": "assistant", "content": "Final answer"}}]}

    with patch.object(client, "_post", side_effect=fake_post):
        resp = client.chat([{"role": "user", "content": "hi"}], max_tokens=512, thinking=True)

    assert len(payloads) == 2
    assert payloads[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert payloads[1]["max_tokens"] >= 2048
    assert resp["choices"][0]["message"]["content"] == "Final answer"


def test_chat_history_trimming(tmp_path: Path):
    hist_path = tmp_path / "chat_history.json"
    mgr = ChatHistoryManager(hist_path)
    for i in range(20):
        mgr.append({"role": "user", "content": f"Message number {i} " + ("x" * 200)})
        mgr.append({"role": "assistant", "content": f"Reply number {i} " + ("y" * 200)})

    trimmed = mgr.trim_to_fit("System prompt", max_ctx=1200, reserve_tokens=400)
    assert trimmed[0]["role"] == "system"
    assert "Earlier Conversation Summary" in trimmed[0]["content"]
    assert len(trimmed) < 41
    assert hist_path.exists()


def test_sentence_snapping_and_duration_planner():
    words = [
        WordItem("Intro", 0.0, 0.5),
        WordItem("done.", 0.6, 1.0),
        WordItem("Setup", 2.0, 2.5),
        WordItem("begins", 2.6, 3.0),
        WordItem("here.", 3.1, 3.5),
        WordItem("Middle", 10.0, 10.5),
        WordItem("action", 20.0, 20.5),
        WordItem("payoff!", 44.0, 44.8),
        WordItem("Afterthought", 46.0, 46.5),
    ]
    tr = TranscriptResult(
        source_id="s1",
        duration_s=60.0,
        segments=[SegmentItem(id=0, start=0.0, end=46.5, text="...", words=words)],
    )
    start, end, excerpt = snap_to_sentence_boundaries(1.8, 44.5, tr, 60.0, min_dur=15.0, max_dur=60.0)
    assert start == pytest.approx(2.0, abs=0.1)
    assert end == pytest.approx(45.1, abs=0.2)
    assert "payoff!" in excerpt

    # Duration planner range across all 4 categories (15-60s, not truncated to 30s)
    for cat in ("quick_reaction", "action_clutch", "funny_setup", "story_explain"):
        target, lo, hi = plan_clip_duration(cat, variation=0.10)
        assert 15.0 <= lo <= target <= hi <= 60.0

    # story_explain (~52s) must NOT be truncated to 30s
    type_defs = load_clip_types()
    j = ClipJudgment(
        candidate_id="c1",
        type="funny",
        clip_category="story_explain",
        start=2.0,
        end=48.0,
        scores=ScoreBreakdown(hook=8, payoff=8, standalone=8, emotion=8, shareability=8),
        title="Story",
        reason="Long story",
    )
    snapped = validate_and_snap_judgment(j, tr, 60.0, type_defs)
    assert snapped is not None
    assert (snapped.end - snapped.start) > 35.0


def test_quote_verification_filter():
    transcript_text = "Wait he is one shot behind the box! Collateral through smoke! Clip that!"
    assert verify_quote_in_transcript("Collateral through smoke", transcript_text)
    assert not verify_quote_in_transcript("completely hallucinated sentence", transcript_text)

    words = [WordItem(w, float(i), float(i) + 0.5) for i, w in enumerate(transcript_text.split())]
    tr = TranscriptResult(
        source_id="s1",
        duration_s=60.0,
        segments=[SegmentItem(id=0, start=0.0, end=20.0, text=transcript_text, words=words)],
    )
    cfg, _ = load_config("laptop_cpu")
    mock_client = MagicMock()
    from clipforge.llm.schemas import TranscriptProposal, TranscriptProposalsResponse

    mock_client.chat_structured.return_value = (
        TranscriptProposalsResponse(
            proposals=[
                TranscriptProposal(start=0.0, end=18.0, reason="good", quote="Collateral through smoke"),
                TranscriptProposal(start=10.0, end=28.0, reason="fake", quote="never said this"),
            ]
        ),
        0,
    )
    props = propose_transcript_candidates(tr, mock_client, "s1", 60.0, cfg)
    assert len(props) == 1
    assert props[0].quote == "Collateral through smoke"


def test_judge_invalid_json_neutral_fallback_and_top_k_vision(tmp_path: Path):
    cfg, _ = load_config("laptop_cpu")
    mock_client = MagicMock()
    mock_client.chat_structured.return_value = (None, 2)

    judge = ClipJudge(cfg, llm_client=mock_client)
    tr = TranscriptResult(source_id="s1", duration_s=120.0, segments=[])
    cands = [
        CandidateClip(
            id=f"c{i:03d}",
            source_id="s1",
            start=float(i * 10),
            end=float(i * 10 + 20),
            duration=20.0,
            peak_score=0.8 - i * 0.05,
            peak_second=i * 10 + 5,
            signals_summary={"audio_energy": 0.5},
            transcript_excerpt="test",
            signal_families=2,
        )
        for i in range(10)
    ]
    judgments = judge.judge_all(cands, tr, 120.0, tmp_path)
    assert len(judgments) > 0
    assert all(j.fallback is True for j in judgments)
    assert all(j.scores.hook == 5 and j.scores.payoff == 5 for j in judgments)
    # Vision only flagged on top <= 8
    assert sum(1 for j in judgments if j.needs_frames) <= 8


def test_render_timeout_fallback_to_libx264(tmp_path: Path):
    cfg, _ = load_config("home_rx580")
    cfg.disk.temp_dir = str(tmp_path / "tmp")
    src = tmp_path / "source.mp4"
    src.write_bytes(b"fake")
    spec = EditSpec(clip_id="c001", source_id="s1", start=0.0, end=20.0)
    out_dir = tmp_path / "renders"

    call_encoders = []

    class FakeProc:
        def __init__(self, enc, fail=False):
            self.enc = enc
            self.fail = fail
            self.stdout = iter(["out_time_us=5000000\n"])
            self.stderr = MagicMock()
            self.stderr.read.return_value = "AMF encoder error" if fail else ""

        def wait(self):
            return 1 if self.fail else 0

        def kill(self):
            pass

    def fake_popen(cmd, **kwargs):
        enc_idx = cmd.index("-c:v") + 1
        enc = cmd[enc_idx]
        call_encoders.append(enc)
        if enc == "h264_amf":
            return FakeProc(enc, fail=True)
        out_file = Path(cmd[-1])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"x" * 2048)
        return FakeProc(enc, fail=False)

    with patch("clipforge.pipeline.render.subprocess.Popen", side_effect=fake_popen):
        out = render_clip(src, spec, None, out_dir, cfg)

    assert call_encoders == ["h264_amf", "libx264"]
    assert out.exists()


def test_rate_csv_and_candidates_all(tmp_path: Path):
    append_clip_rating(tmp_path, "c001", "9", note="great clutch", scores_summary={"hook": 9})
    csv_path = tmp_path / "clip-labels.csv"
    assert csv_path.exists()
    rows = list(csv.reader(csv_path.open("r", encoding="utf-8")))
    assert rows[0][:5] == ["clip_id", "scores", "rating", "timestamp", "note"]
    assert "primary_emotion" in rows[0] and "humor_type" in rows[0]
    assert rows[1][0] == "c001"
    assert rows[1][2] == "9"


# --- Added for v1.1 ingest/ffmpeg/routing fixes --- 

def test_ytdlp_receives_ffmpeg_location(tmp_path, monkeypatch):
    from clipforge.pipeline import ingest as ing

    cfg, _ = load_config("laptop_cpu")
    cfg.paths.tools = str(tmp_path / "tools")
    ff_dir = tmp_path / "tools" / "ffmpeg"
    ff_dir.mkdir(parents=True)
    ff = ff_dir / "ffmpeg.exe"
    ff.write_text("fake", encoding="utf-8")

    captured = []

    class FakeYDL:
        def __init__(self, opts):
            captured.append(opts)
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def extract_info(self, url, download=False):
            return {"id": "abc", "title": "t", "extractor_key": "youtube", "duration": 10}
        def download(self, urls):
            out = tmp_path / "work" / "s_youtube_abc" / "s_youtube_abc.part_dl.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"mp4")

    monkeypatch.setitem(__import__("sys").modules, "yt_dlp", type("M", (), {"YoutubeDL": FakeYDL}))
    with patch.object(ing, "_find_ffmpeg_bin", return_value=str(ff)):
        mp4, info, sid = ing.download_url("https://youtube.com/watch?v=abc", tmp_path / "work", cfg)
    assert any(o.get("ffmpeg_location") == str(ff_dir) for o in captured)
    assert mp4.exists()


def test_ffmpeg_not_found_error_mapping():
    from clipforge.pipeline.ingest import DownloadStalledError, DownloadTimeoutError
    msg = map_ytdlp_error("You have requested merging of multiple formats but ffmpeg is not installed")
    assert "ffmpeg not found" in msg.lower()
    assert "launch.bat --doctor" in msg.lower()
    assert "stalled" in map_ytdlp_error(DownloadStalledError("no bytes received for 120s")).lower()
    assert "timed out" in map_ytdlp_error(DownloadTimeoutError("exceeded total timeout of 3600s")).lower()


def test_lenient_url_detection_and_normalize():
    from clipforge.pipeline.ingest import looks_like_url, normalize_ingest_target
    assert looks_like_url("www.youtube.com/watch?v=x")
    assert looks_like_url("youtube.com/watch?v=x")
    assert looks_like_url("m.youtube.com/watch?v=x")
    assert looks_like_url("youtu.be/abc")
    assert looks_like_url("clips.twitch.tv/Abc")
    assert not looks_like_url("not_a_url_or_file")
    kind, norm = normalize_ingest_target("www.youtube.com/watch?v=x")
    assert kind == "url" and norm == "https://www.youtube.com/watch?v=x"
    kind, msg = normalize_ingest_target("definitely_not_a_file_or_url")
    assert kind == "invalid"
    assert "https://" in msg


# --- Word cleanup: dirty whisper token lists must become clean words ---

def test_clean_words_merges_clitics_and_drops_punct_only():
    words = [
        WordItem("I", 0.0, 0.2),
        WordItem("'m", 0.2, 0.5),
        WordItem("My", 1.0, 1.2),
        WordItem("bad", 1.2, 1.5),
        WordItem(".", 1.5, 1.55),
        WordItem("[music]", 2.0, 2.1),
    ]
    cleaned = clean_words(words)
    assert [w.word for w in cleaned] == ["I'm", "My", "bad."]
    assert cleaned[0].end == pytest.approx(0.5)
    assert cleaned[2].word == "bad."


def test_clean_words_merges_subword_continuations():
    words = [
        WordItem("##m", 0.0, 0.3),
        WordItem("##oney", 0.3, 0.6),
    ]
    cleaned = clean_words(words)
    assert [w.word for w in cleaned] == ["money"]


def test_clean_words_does_not_merge_normal_adjacent_words():
    words = [
        WordItem("what", 0.0, 0.2),
        WordItem("the", 0.2, 0.45),
        WordItem("deal", 0.45, 0.7),
    ]
    cleaned = clean_words(words)
    assert [w.word for w in cleaned] == ["what", "the", "deal"]


def test_transcript_words_are_cleaned():
    tr = TranscriptResult(
        source_id="s1",
        duration_s=10.0,
        segments=[
            SegmentItem(
                id=0, start=0.0, end=10.0,
                text="I 'm My bad .",
                words=[WordItem("I", 0.0, 0.2), WordItem("'m", 0.2, 0.5), WordItem("My", 1.0, 1.2),
                       WordItem("bad", 1.2, 1.5), WordItem(".", 1.5, 1.55)],
            ),
        ],
    )
    assert [w.word for w in tr.words] == ["I'm", "My", "bad."]


def test_format_seconds_mmss_rolls_minutes():
    assert format_seconds_mmss(1140.0) == "19:00.0"
    assert format_seconds_mmss(18.4) == "00:18.4"
    assert format_seconds_mmss(45.3) == "00:45.3"


def test_ingest_source_tool(tmp_path):
    from clipforge.tools.registry import ToolRegistry
    from clipforge.pipeline.ingest import SourceMetadata, VideoStreamInfo, AudioStreamInfo

    cfg, _ = load_config("laptop_cpu")
    proj_dir = tmp_path / "proj"
    (proj_dir / "clips").mkdir(parents=True)
    reg = ToolRegistry(proj_dir, cfg=cfg, profile_name="laptop_cpu")

    fake_meta = SourceMetadata(
        source_id="s_test", file_path="C:/v.mp4", duration_s=12.3, size_bytes=100,
        video=VideoStreamInfo(0, "h264", 1920, 1080, 12.3, 30.0, "30/1", "30/1", False, 0.0),
        audio=AudioStreamInfo(1, "aac", 48000, 2, 0.0),
        title="t", uploader="u", source_url="https://youtube.com/watch?v=x",
    )
    with patch("clipforge.pipeline.manager.PipelineManager.ingest", return_value=fake_meta) as m:
        ok, res, msg = reg.execute("ingest_source", {"target": "https://youtube.com/watch?v=x"})
    assert ok is True
    assert res["source_id"] == "s_test"
    assert m.call_args[0][0] == "https://youtube.com/watch?v=x"
    assert "s_test" in msg
