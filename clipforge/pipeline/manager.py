"""
Pipeline manager: high-level coordinator for ingest, transcribe, signals, candidates.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from clipforge.config import ClipForgeConfig, resolve
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.pipeline.candidates import CandidateClip, generate_candidates
from clipforge.pipeline.ingest import SourceMetadata, ingest_source, ingest_url, is_url
from clipforge.pipeline.signals import SignalsTimeline, compute_signals
from clipforge.pipeline.transcribe import Transcriber, TranscriptResult

log = get_logger("pipeline.manager")


class PipelineManager:
    def __init__(self, cfg: ClipForgeConfig, project_name: str, profile_name: str = "laptop_cpu") -> None:
        self.cfg = cfg
        self.project_name = project_name
        self.profile_name = profile_name
        self.proj_dir = resolve(cfg.paths.projects) / project_name
        self.work_dir = self.proj_dir / "work"
        self.sources_dir = self.proj_dir / "sources"
        self.transcriber = Transcriber(cfg)
        self.last_timings: Dict[str, float] = {}
        self.last_judge_avg_latency_ms: float = 0.0

    def ingest(self, target: Path | str, copy_source: bool = False) -> SourceMetadata:
        from clipforge.pipeline.ingest import normalize_ingest_target

        if isinstance(target, Path):
            normalized_target: Path | str = target
            kind = "file"
        else:
            kind, normalized = normalize_ingest_target(str(target))
            if kind == "invalid":
                raise RuntimeError(normalized)
            normalized_target = normalized if kind == "url" else Path(normalized)

        if kind == "url":
            meta, wav_path = ingest_url(
                url=str(normalized_target),
                work_dir=self.work_dir,
                cfg=self.cfg,
            )
        else:
            meta, wav_path = ingest_source(
                file_path=Path(normalized_target),
                work_dir=self.work_dir,
                cfg=self.cfg,
                copy_source=copy_source,
                sources_dir=self.sources_dir,
            )
        self._record_source_in_project(meta)
        return meta

    def _record_source_in_project(self, meta: SourceMetadata) -> None:
        proj_json = self.proj_dir / "project.json"
        if not proj_json.exists():
            return
        with open(proj_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        sources = data.get("sources", [])
        if not any(s.get("source_id") == meta.source_id for s in sources):
            sources.append({
                "source_id": meta.source_id,
                "file_path": meta.file_path,
                "duration_s": meta.duration_s,
            })
            data["sources"] = sources
            with open(proj_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

    def scan(
        self,
        source_id: Optional[str] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
        llm_client: Optional[Any] = None,
    ) -> List[CandidateClip]:
        """
        Execute scan: transcribe -> signals -> candidates.
        """
        if not source_id:
            # Pick first available source from project.json
            proj_json = self.proj_dir / "project.json"
            if proj_json.exists():
                with open(proj_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                sources = data.get("sources", [])
                if sources:
                    source_id = sources[0]["source_id"]
        if not source_id:
            raise RuntimeError("No source found to scan. Ingest a video first via /ingest.")

        s_work = self.work_dir / source_id
        meta_json = s_work / "metadata.json"
        if not meta_json.exists():
            raise RuntimeError(f"Metadata not found for source {source_id}")

        with open(meta_json, "r", encoding="utf-8") as f:
            meta_dict = json.load(f)

        dur_s = float(meta_dict["duration_s"])
        wav_path = s_work / "audio.wav"

        from clipforge.pipeline.timings import record_timing
        self.last_timings = {}

        # 1. Transcribe
        log.info("Starting transcription for %s", source_id)
        t0 = time.monotonic()
        transcript = self.transcriber.transcribe(
            audio_wav=wav_path,
            source_id=source_id,
            total_duration_s=dur_s,
            work_dir=s_work,
            progress_cb=progress_cb,
        )
        t_transcribe = time.monotonic() - t0
        self.last_timings["transcribe"] = t_transcribe
        record_timing(self.cfg, self.profile_name, "transcribe", t_transcribe, dur_s)

        # 2. Signals
        log.info("Computing signals for %s", source_id)
        t0 = time.monotonic()
        chat_file = s_work / "chat.json"
        timeline = compute_signals(
            source_id=source_id,
            wav_path=wav_path,
            duration_s=dur_s,
            transcript=transcript,
            cfg=self.cfg,
            work_dir=s_work,
            chat_file=chat_file if chat_file.exists() else None,
        )
        t_signals = time.monotonic() - t0
        self.last_timings["signals"] = t_signals
        record_timing(self.cfg, self.profile_name, "signals", t_signals, dur_s)

        # 3. Candidates
        log.info("Generating candidates for %s", source_id)
        t0 = time.monotonic()
        vpath = Path(meta_dict["file_path"]) if meta_dict.get("file_path") else None
        candidates = generate_candidates(
            timeline=timeline,
            transcript=transcript,
            cfg=self.cfg,
            work_dir=s_work,
            video_path=vpath,
        )
        t_cand = time.monotonic() - t0
        self.last_timings["candidates"] = t_cand
        record_timing(self.cfg, self.profile_name, "candidates", t_cand, dur_s)

        if llm_client is not None and candidates:
            # Judge (emotion/humor + rubric) then context-gate the best few.
            from clipforge.pipeline.judge import ClipJudge

            log.info("Judging %d candidates with Qwen", len(candidates))
            t0 = time.monotonic()
            judge = ClipJudge(self.cfg, llm_client)
            judgments = judge.judge_all(candidates, transcript, dur_s, s_work)
            t_judge = time.monotonic() - t0
            self.last_timings["judge"] = t_judge
            record_timing(self.cfg, self.profile_name, "judge", t_judge, dur_s)
            self.last_judge_avg_latency_ms = getattr(judge, "last_judge_avg_latency_ms", 0.0)

            by_id = {j.candidate_id: j for j in judge.last_judged_all} if judge.last_judged_all else {j.candidate_id: j for j in judgments}
            min_score = float(getattr(self.cfg.judge, "min_score", None) or self.cfg.judge.min_overall or 5.0)
            enriched: List[CandidateClip] = []
            rejected: List[CandidateClip] = []
            for cand in candidates:
                j = by_id.get(cand.id)
                if j is None:
                    continue
                if j.gate_failed or (not j.fallback and j.overall is not None and float(j.overall) < min_score):
                    rejected.append(cand)
                    continue
                cand.start = j.start
                cand.end = j.end
                cand.duration = round(j.end - j.start, 2)
                cand.overall = j.overall
                cand.primary_emotion = j.primary_emotion
                cand.emotion_label = j.emotion_label
                cand.intensity = j.intensity
                cand.humor_type = j.humor_type
                cand.punchline_quote = j.punchline_quote or ""
                cand.reason = j.reason or cand.reason
                cand.suggested_type = j.type or cand.suggested_type
                enriched.append(cand)
            enriched.sort(key=lambda c: (c.overall if c.overall is not None else -1), reverse=True)
            with open(s_work / "candidates.json", "w", encoding="utf-8") as f:
                json.dump([asdict(c) for c in enriched], f, indent=2)
            if rejected:
                with open(s_work / "candidates_rejected.json", "w", encoding="utf-8") as f:
                    json.dump([asdict(replace(c, status="rejected")) for c in rejected], f, indent=2)
            return enriched

        return candidates

    def get_candidates(self, source_id: Optional[str] = None, include_rejected: bool = False) -> List[CandidateClip]:
        if not source_id:
            proj_json = self.proj_dir / "project.json"
            if proj_json.exists():
                with open(proj_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                sources = data.get("sources", [])
                if sources:
                    source_id = sources[0]["source_id"]
        if not source_id:
            return []

        cand_json = self.work_dir / source_id / "candidates.json"
        if not cand_json.exists():
            return []
        with open(cand_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        accepted = [CandidateClip(**c) for c in data]
        if not include_rejected:
            return accepted

        rejected: List[CandidateClip] = []
        rej_json = self.work_dir / source_id / "candidates_rejected.json"
        if rej_json.exists():
            with open(rej_json, "r", encoding="utf-8") as f:
                rej_data = json.load(f)
            rejected = [CandidateClip(**c) for c in rej_data]
        seen = {c.id for c in accepted}
        merged = [c for c in accepted if c.status != "rejected"]
        merged += [c for c in rejected if c.id not in seen]
        return merged
