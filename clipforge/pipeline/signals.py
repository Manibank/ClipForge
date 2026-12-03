"""
Signals pipeline stage (no LLM).
Computes per-second features from audio.wav and transcript:
- audio_energy (RMS spike vs baseline)
- laughter_like (high spectral energy bursts + transcript laughter markers)
- speech_burst (words/sec jumps, fast speech energy)
- silence map (dead air detection)
- keyword spotting
- chat_velocity (messages/sec spikes if live chat replay exists)
- scene_change (ffmpeg scene detect)
Combines features using weighted linear model into score timeline.
"""
from __future__ import annotations

import json
import math
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from clipforge.config import ClipForgeConfig
from clipforge.evalkit.logging_helpers import get_logger
from clipforge.pipeline.transcribe import TranscriptResult

log = get_logger("pipeline.signals")


@dataclass
class SecondSignal:
    second: int
    audio_energy: float = 0.0
    laughter_like: float = 0.0
    speech_burst: float = 0.0
    chat_velocity: float = 0.0
    keyword: float = 0.0
    scene_change: float = 0.0
    hype_density: float = 0.0
    signal_families: int = 0
    is_silence: bool = False
    combined_score: float = 0.0


EVERYDAY_STOPWORDS = {
    "what", "how", "why", "go", "no", "yes", "wait", "oh", "god",
    "lets", "let's", "chat", "run", "jump",
}

STRICT_HYPE_WORDS = {
    "insane", "unbelievable", "impossible", "clutch", "headshot", "ace",
    "wipe", "squad", "rampage", "legendary", "crazy", "unreal", "holy",
    "bro", "clip", "clipped", "screaming", "rekt", "destroyed", "one-shot",
    "oneshot", "collateral", "no-scope", "noscope", "wtf", "omg", "pog",
    "poggers", "sheesh", "cinema", "jackpot", "miracle", "comeback",
}


@dataclass
class SilenceInterval:
    start: float
    end: float
    duration: float


@dataclass
class SignalsTimeline:
    source_id: str
    duration_s: float
    seconds: List[SecondSignal]
    silence_intervals: List[SilenceInterval]

    def get_score_array(self) -> np.ndarray:
        return np.array([s.combined_score for s in self.seconds], dtype=np.float32)


def _load_wav_samples(wav_path: Path) -> Tuple[np.ndarray, int]:
    """Read mono 16-bit PCM WAV into normalized numpy float array (-1.0 to 1.0)."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        dtype = np.int16
        scale = 32768.0
    else:
        dtype = np.uint8
        scale = 128.0

    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32) / scale
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    return samples, rate


def compute_audio_features(
    wav_path: Path,
    total_seconds: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[SilenceInterval]]:
    """
    Computes per-second:
    1. audio_energy: RMS spike relative to rolling baseline
    2. laughter_like: high-frequency spectral flatness / energy variance
    3. is_silence: binary mask for silence trimming
    Returns (energy_per_sec, laughter_per_sec, silence_mask, silence_intervals).
    """
    samples, rate = _load_wav_samples(wav_path)
    total_len = len(samples)

    energy_scores = np.zeros(total_seconds, dtype=np.float32)
    laughter_scores = np.zeros(total_seconds, dtype=np.float32)
    silence_mask = np.zeros(total_seconds, dtype=bool)

    silence_threshold = 0.015  # ~ -36 dB

    for sec in range(total_seconds):
        s_idx = sec * rate
        e_idx = min(total_len, (sec + 1) * rate)
        if s_idx >= total_len:
            silence_mask[sec] = True
            continue

        chunk = samples[s_idx:e_idx]
        if len(chunk) == 0:
            silence_mask[sec] = True
            continue

        # RMS Energy
        rms = float(np.sqrt(np.mean(chunk**2)))
        energy_scores[sec] = rms

        if rms < silence_threshold:
            silence_mask[sec] = True

        # Spectral high-band content (simple difference filter approximation)
        diff = np.diff(chunk)
        high_energy = float(np.mean(diff**2))
        spectral_ratio = high_energy / (rms**2 + 1e-6)
        laughter_scores[sec] = min(1.0, spectral_ratio * 0.1)

    # Normalize energy vs rolling 60s baseline (dB jump over previous minute)
    rolling_baseline = np.zeros(total_seconds, dtype=np.float32)
    for sec in range(total_seconds):
        start = max(0, sec - 60)
        end = sec if sec > 0 else 1
        rolling_baseline[sec] = float(np.median(energy_scores[start:end])) + 1e-4

    # dB jump over previous minute (20 * log10(rms / baseline)), normalized 0..1 over +3..+15 dB
    db_jump = 20.0 * np.log10(np.maximum(energy_scores, 1e-5) / np.maximum(rolling_baseline, 1e-5))
    norm_energy = np.clip((db_jump - 3.0) / 12.0, 0.0, 1.0)

    # Normalize laughter scores to 0..1
    max_laugh = np.max(laughter_scores) if len(laughter_scores) > 0 else 1.0
    norm_laughter = laughter_scores / (max_laugh if max_laugh > 0 else 1.0)

    # Detect contiguous silence intervals
    silence_intervals: List[SilenceInterval] = []
    in_silence = False
    sil_start = 0.0

    for sec in range(total_seconds):
        if silence_mask[sec] and not in_silence:
            in_silence = True
            sil_start = float(sec)
        elif not silence_mask[sec] and in_silence:
            in_silence = False
            dur = float(sec) - sil_start
            if dur >= 0.5:
                silence_intervals.append(SilenceInterval(start=sil_start, end=float(sec), duration=dur))

    if in_silence:
        dur = float(total_seconds) - sil_start
        if dur >= 0.5:
            silence_intervals.append(SilenceInterval(start=sil_start, end=float(total_seconds), duration=dur))

    return norm_energy, norm_laughter, silence_mask, silence_intervals


def compute_transcript_features(
    transcript: TranscriptResult,
    total_seconds: int,
    keywords: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes per-second:
    1. speech_burst: words per second spikes (normalized 0..1)
    2. laughter_markers: bonus from text laughter [laughter], haha, lol, etc.
    3. keyword_scores: match against configured domain keywords
    """
    word_counts = np.zeros(total_seconds, dtype=np.float32)
    laugh_text = np.zeros(total_seconds, dtype=np.float32)
    keyword_hits = np.zeros(total_seconds, dtype=np.float32)

    laugh_tokens = {"haha", "hahaha", "lol", "lmao", "[laughter]", "giggle", "kekw", "rofl"}
    clean_keywords = [k.lower().strip() for k in keywords if k.strip()]

    for w in transcript.words:
        sec = int(w.start)
        if 0 <= sec < total_seconds:
            word_counts[sec] += 1.0

            clean_word = w.word.lower().strip(".,!?:;\"'()[]")
            if clean_word in laugh_tokens or any(tok in clean_word for tok in ["haha", "lmao"]):
                laugh_text[sec] = 1.0

            for kw in clean_keywords:
                if kw in clean_word:
                    keyword_hits[sec] = 1.0

    # Words/sec jumps (> 3 words/sec is fast speech burst)
    burst_norm = np.clip(word_counts / 4.0, 0.0, 1.0)
    return burst_norm, laugh_text, keyword_hits


def compute_hype_density(
    transcript: TranscriptResult,
    total_seconds: int,
    window_s: int = 52,
    min_hits: int = 5,
) -> np.ndarray:
    """
    Count strict hype-word hits in a ~52s sliding window or exclamation bursts.
    Excludes everyday stopwords (what, how, why, go, no, yes, wait, oh, god, lets, chat, run, jump).
    """
    hits_per_sec = np.zeros(total_seconds, dtype=np.float32)
    excl_per_sec = np.zeros(total_seconds, dtype=np.float32)

    for w in transcript.words:
        sec = int(w.start)
        if not (0 <= sec < total_seconds):
            continue
        raw = w.word.strip()
        if "!" in raw:
            excl_per_sec[sec] += 1.0
        clean = raw.lower().strip(".,!?:;\"'()[]")
        if clean in EVERYDAY_STOPWORDS:
            continue
        if clean in STRICT_HYPE_WORDS:
            hits_per_sec[sec] += 1.0

    density = np.zeros(total_seconds, dtype=np.float32)
    half = max(1, window_s // 2)
    for sec in range(total_seconds):
        lo = max(0, sec - half)
        hi = min(total_seconds, sec + half + 1)
        win_hits = float(np.sum(hits_per_sec[lo:hi]))
        excl_burst = float(np.sum(excl_per_sec[max(0, sec - 5):min(total_seconds, sec + 6)]))
        if win_hits >= min_hits or excl_burst >= 2.0:
            density[sec] = min(1.0, max(win_hits / float(min_hits * 2), excl_burst / 4.0))
    return density


def compute_chat_velocity(
    chat_file: Optional[Path],
    total_seconds: int,
) -> np.ndarray:
    """Computes messages/sec if YouTube live chat replay json exists."""
    chat_vel = np.zeros(total_seconds, dtype=np.float32)
    if not chat_file or not chat_file.exists():
        return chat_vel

    try:
        with open(chat_file, "r", encoding="utf-8") as f:
            chat_data = json.load(f)
        for msg in chat_data:
            ts = int(msg.get("timestamp_s", msg.get("timestamp", -1)))
            if 0 <= ts < total_seconds:
                chat_vel[ts] += 1.0

        max_c = np.max(chat_vel) if len(chat_vel) > 0 else 1.0
        if max_c > 0:
            chat_vel = chat_vel / max_c
    except Exception as e:
        log.warning("Could not read chat replay file: %s", e)

    return chat_vel


def compute_signals(
    source_id: str,
    wav_path: Path,
    duration_s: float,
    transcript: TranscriptResult,
    cfg: ClipForgeConfig,
    work_dir: Path,
    chat_file: Optional[Path] = None,
) -> SignalsTimeline:
    """Compute per-second feature vector and linear combined score."""
    signals_json = work_dir / "signals.json"
    if signals_json.exists():
        log.info("Loading cached signals for %s", source_id)
        with open(signals_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        seconds = [SecondSignal(**s) for s in data["seconds"]]
        silence_intervals = [SilenceInterval(**si) for si in data.get("silence_intervals", [])]
        return SignalsTimeline(source_id=source_id, duration_s=duration_s, seconds=seconds, silence_intervals=silence_intervals)

    from clipforge.pipeline.timings import make_rich_progress

    total_seconds = max(1, int(math.ceil(duration_s)))

    with make_rich_progress() as prog:
        task = prog.add_task("Computing signals", total=4)
        norm_energy, norm_laughter, silence_mask, silence_intervals = compute_audio_features(wav_path, total_seconds)
        prog.update(task, advance=1)
        burst_norm, laugh_text, keyword_hits = compute_transcript_features(transcript, total_seconds, cfg.signals.keywords)
        hype_density = compute_hype_density(transcript, total_seconds)
        prog.update(task, advance=1)
        chat_vel = compute_chat_velocity(chat_file, total_seconds)
        prog.update(task, advance=1)

        # Combine audio laughter and transcript laughter marker
        combined_laughter = np.clip(norm_laughter * 0.7 + laugh_text * 0.5, 0.0, 1.0)

        weights = cfg.signals.weights
        second_signals: List[SecondSignal] = []

        for sec in range(total_seconds):
            a_en = float(norm_energy[sec])
            laug = float(combined_laughter[sec])
            burs = float(burst_norm[sec])
            c_ve = float(chat_vel[sec])
            k_wd = float(keyword_hits[sec])
            h_dn = float(hype_density[sec])
            sc_c = 0.0  # Scene change default

            # Count independent active signal families
            audio_active = (a_en >= 0.25) or (laug >= 0.35)
            speech_active = (h_dn > 0.0) or (burs >= 0.50) or (k_wd > 0.0)
            chat_active = c_ve >= 0.25
            visual_active = sc_c >= 0.35

            families = int(audio_active) + int(speech_active) + int(chat_active) + int(visual_active)

            # Picture-only signals (menus, scene cuts) must not carry a candidate alone
            if visual_active and not (audio_active or speech_active or chat_active):
                score = 0.0
            else:
                score = (
                    weights.audio_energy * a_en
                    + weights.laughter_like * laug
                    + weights.speech_burst * max(burs, h_dn)
                    + weights.chat_velocity * c_ve
                    + weights.keyword * max(k_wd, h_dn)
                    + weights.scene_change * sc_c
                )
                if families >= 2:
                    score += 0.12 * (families - 1)

            second_signals.append(
                SecondSignal(
                    second=sec,
                    audio_energy=a_en,
                    laughter_like=laug,
                    speech_burst=burs,
                    chat_velocity=c_ve,
                    keyword=k_wd,
                    scene_change=sc_c,
                    hype_density=h_dn,
                    signal_families=families,
                    is_silence=bool(silence_mask[sec]),
                    combined_score=float(min(1.0, max(0.0, score))),
                )
            )
        prog.update(task, advance=1)

    timeline = SignalsTimeline(
        source_id=source_id,
        duration_s=duration_s,
        seconds=second_signals,
        silence_intervals=silence_intervals,
    )

    with open(signals_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_id": source_id,
                "duration_s": duration_s,
                "seconds": [asdict(s) for s in second_signals],
                "silence_intervals": [asdict(si) for si in silence_intervals],
            },
            f,
            indent=2,
        )

    log.info("Signals computed for %s (%d seconds)", source_id, total_seconds)
    return timeline
