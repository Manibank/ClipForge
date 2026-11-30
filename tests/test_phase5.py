"""
Phase 5 acceptance tests.
Acceptance requirements (§16):
- Golden set evaluation produces markdown report
- /rate appends user feedback to ratings.jsonl
- End-to-end integration check
"""
from __future__ import annotations

import json
from pathlib import Path
import pytest

from clipforge.evalkit.evaluator import append_clip_rating, compute_overlap_pct, evaluate_golden_set


class TestGoldenSetEvaluation:
    def test_overlap_percentage_math(self):
        # Full overlap
        assert compute_overlap_pct(10.0, 20.0, 10.0, 20.0) == 1.0
        # 50% overlap (10-20 with 15-25: overlap 15-20 = 5s / min(10, 10) = 0.5)
        assert compute_overlap_pct(10.0, 20.0, 15.0, 25.0) == 0.5
        # No overlap
        assert compute_overlap_pct(10.0, 20.0, 30.0, 40.0) == 0.0

    def test_evaluate_golden_set_generates_report(self, tmp_path):
        golden_file = tmp_path / "stream1_golden.json"
        golden_data = [
            {"start": 10.0, "end": 25.0, "type": "funny"},
            {"start": 50.0, "end": 70.0, "type": "hype"},
        ]
        golden_file.write_text(json.dumps(golden_data), encoding="utf-8")

        predicted_clips = [
            {"id": "c1", "start": 12.0, "end": 26.0, "type": "funny", "overall": 8.5},
            {"id": "c2", "start": 90.0, "end": 110.0, "type": "suspense", "overall": 7.0},
        ]

        reports_dir = tmp_path / "reports"
        report = evaluate_golden_set(golden_file, predicted_clips, top_n=5, reports_dir=reports_dir)

        assert report.num_golden == 2
        # c1 matches golden range 1 (10-25 vs 12-26 has overlap 13s / 14s > 0.5)
        assert report.recall_at_top_n == 0.5
        assert Path(report.report_path).exists()
        report_text = Path(report.report_path).read_text(encoding="utf-8")
        assert "Recall @" in report_text
        assert "stream1_golden" in report_text

    def test_append_clip_rating(self, tmp_path):
        append_clip_rating(tmp_path, clip_id="k001", rating="up", note="Great hook!", score=8.5)
        ratings_file = tmp_path / "ratings.jsonl"
        assert ratings_file.exists()
        lines = ratings_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["clip_id"] == "k001"
        assert record["rating"] == "up"
        assert record["note"] == "Great hook!"
