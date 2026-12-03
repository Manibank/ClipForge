"""
Config loader: merges config.yaml + profile override + project override + CLI flags.
All paths are resolved relative to ROOT (the ClipForge folder).
Unknown keys in YAML are errors (strict mode via pydantic).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Root resolution
# ---------------------------------------------------------------------------

def _find_root() -> Path:
    """Walk up from this file to find the ClipForge root (contains config/)."""
    here = Path(__file__).resolve().parent
    for candidate in [here.parent, here]:
        if (candidate / "config" / "config.yaml").exists():
            return candidate
    # Fallback: cwd
    cwd = Path.cwd()
    if (cwd / "config" / "config.yaml").exists():
        return cwd
    raise RuntimeError(
        "Cannot locate ClipForge root. Run from the ClipForge directory."
    )


ROOT: Path = _find_root()


def resolve(rel: str) -> Path:
    """Resolve a config-relative path to an absolute Path."""
    return (ROOT / rel).resolve()


# ---------------------------------------------------------------------------
# Sub-config models (strict — extra fields forbidden)
# ---------------------------------------------------------------------------

class AppConfig(BaseModel):
    model_config = {"extra": "forbid"}
    name: str = "ClipForge"
    version: str = "0.1.0"
    log_level: str = "INFO"


class PathsConfig(BaseModel):
    model_config = {"extra": "forbid"}
    projects: str = "projects"
    cache: str = "cache"
    tmp: str = "cache/tmp"
    logs: str = "logs"
    bin: str = "bin"
    tools: str = "tools"
    models: str = "models"
    eval: str = "eval"
    assets: str = "assets"


class DiskConfig(BaseModel):
    model_config = {"extra": "forbid"}
    min_free_gb: float = 20.0
    temp_dir: str = "cache/tmp"
    cache_max_gb: float = 30.0


class LLMConfig(BaseModel):
    model_config = {"extra": "forbid"}
    host: str = "127.0.0.1"
    port: int = 8080
    ctx: int = 8192
    max_ctx: int = 16384
    thinking_default: bool = False
    json_temperature: float = 0.2
    chat_temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    max_tool_iterations: int = 6
    health_timeout_s: int = 60
    request_timeout_s: int = 120
    ngl: int = 0
    kv_cache_type_k: str = "q8_0"
    kv_cache_type_v: str = "q8_0"
    flash_attn: bool = True
    parallel_slots: int = 1


class WhisperConfig(BaseModel):
    model_config = {"extra": "forbid"}
    model: Optional[str] = None
    model_size: Optional[str] = None
    language: str = "auto"
    vad: bool = True
    word_timestamps: bool = True
    chunk_len_s: int = 300
    chunk_overlap_s: int = 10
    device: str = "cpu"
    workers: int = 4
    threads: int = 0        # 0 = max(1, cpu_count // workers)
    beam_size: int = 1
    force_workers: Optional[int] = None  # if set, overrides RAM guard; target 4 workers x 3 threads


class HookConfig(BaseModel):
    model_config = {"extra": "forbid"}
    enabled: bool = True   # global toggle; /hook off sets this to false
    seconds: float = 2.5   # how many seconds to burn the hook at the top


class AMFConfig(BaseModel):
    model_config = {"extra": "forbid"}
    usage: str = "high_quality"
    quality: str = "quality"
    rc: str = "vbr_peak"
    bitrate: str = "12M"
    maxrate: str = "16M"


class X264Config(BaseModel):
    model_config = {"extra": "forbid"}
    preset: str = "veryfast"
    crf: int = 18


class AudioEncConfig(BaseModel):
    model_config = {"extra": "forbid"}
    codec: str = "aac"
    bitrate: str = "192k"
    rate: int = 48000


class FFmpegConfig(BaseModel):
    model_config = {"extra": "forbid"}
    encoder: str = "auto"
    fps: int = 30
    amf: AMFConfig = Field(default_factory=AMFConfig)
    x264: X264Config = Field(default_factory=X264Config)
    audio: AudioEncConfig = Field(default_factory=AudioEncConfig)
    max_threads: int = 4
    output_width: int = 1080
    output_height: int = 1920


class IngestConfig(BaseModel):
    model_config = {"extra": "forbid"}
    make_proxy: bool = False
    proxy_height: int = 360
    copy_sources: bool = False
    ytdlp_format: str = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"
    ytdlp_timeout_s: int = 3600
    ytdlp_stall_timeout_s: int = 120
    audio_sample_rate: int = 16000


class SignalWeights(BaseModel):
    model_config = {"extra": "forbid"}
    audio_energy: float = 0.25
    laughter_like: float = 0.20
    speech_burst: float = 0.10
    chat_velocity: float = 0.25
    keyword: float = 0.10
    scene_change: float = 0.10


class SignalsConfig(BaseModel):
    model_config = {"extra": "forbid"}
    weights: SignalWeights = Field(default_factory=SignalWeights)
    keywords: List[str] = Field(default_factory=list)
    scene_threshold: float = 0.4
    window_s: float = 1.0


class CandidatesConfig(BaseModel):
    model_config = {"extra": "forbid"}
    per_hour: int = 24
    preroll_s: List[float] = Field(default_factory=lambda: [3.0, 8.0])
    min_gap_s: float = 20.0
    top_k_for_frames: int = 8
    frame_max_n: int = 6
    frame_max_px: int = 336


class JudgeConfig(BaseModel):
    model_config = {"extra": "forbid"}
    min_overall: int = 5
    min_score: float = 5.0            # Reject clips whose final overall is below this (real score, not placeholder)
    frame_top_k: int = 8
    overlap_reject_pct: float = 0.30
    transcript_max_chars: int = 2000
    max_judge: int = 16            # only the top signal candidates reach the LLM
    context_gate_top_k: int = 8    # context-gate the top N judged clips
    context_window_s: float = 20.0 # transcript context before/after a clip
    context_max_loops: int = 2     # extension attempts before dropping a clip


class ReframeConfig(BaseModel):
    model_config = {"extra": "forbid"}
    default_mode: str = "center_crop"
    face_sample_fps: float = 1.0
    face_corner_fraction: float = 0.35
    ema_alpha: float = 0.08
    hud_aware_crop: bool = False


class CaptionsConfig(BaseModel):
    model_config = {"extra": "forbid"}
    default_preset: str = "bold_karaoke"
    style: str = "bold_yellow"          # clean | bold_yellow | karaoke_pop | classic_best
    quality: str = "best"                # best | fast (two-pass caption transcription)
    burn_in: bool = True
    words_per_line: int = 3
    uppercase: bool = True
    max_lines: int = 2
    font: Optional[str] = None          # None = preset font, with safe Arial fallback
    safe_margin_v: int = 120            # px from bottom (keeps captions off facecam)
    emphasis_words: List[str] = Field(default_factory=lambda: [
        "insane", "unbelievable", "impossible", "clutch", "headshot", "ace",
        "wipe", "legendary", "crazy", "unreal", "holy", "clip", "rekt",
        "destroyed", "collateral", "no-scope", "noscope", "wtf", "omg", "pog",
        "poggers", "sheesh", "cinema", "jackpot", "miracle", "comeback",
    ])


class LayoutConfig(BaseModel):
    model_config = {"extra": "forbid"}
    default: str = "crop_fill"               # auto | split | pip | blurfill | center_crop | stacked | crop_fill
    facecam_corner: str = "top_right"   # fallback corner when detection is ambiguous
    pip_scale: float = 0.28             # facecam width as fraction of output width
    split_face_ratio: float = 0.35      # facecam share of vertical canvas in split layout
    sample_frames: int = 12             # frames sampled across the source for facecam detection
    min_face_hits: int = 3              # consistent detections required to trust a facecam


class SchedulerConfig(BaseModel):
    model_config = {"extra": "forbid"}
    max_cpu_workers: int = 1
    ffmpeg_priority: str = "below_normal"
    job_db: str = "cache/jobs.db"
    exclusive_gpu: bool = False


class LoggingConfig(BaseModel):
    model_config = {"extra": "forbid"}
    app_log: str = "logs/app.log"
    llm_log: str = "logs/llm_calls.jsonl"
    tools_log: str = "logs/tools.jsonl"
    rotate_mb: int = 20
    rotate_count: int = 5


# ---------------------------------------------------------------------------
# Root config model
# ---------------------------------------------------------------------------

class ClipForgeConfig(BaseModel):
    model_config = {"extra": "forbid"}

    app: AppConfig = Field(default_factory=AppConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    disk: DiskConfig = Field(default_factory=DiskConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    whisper: WhisperConfig = Field(default_factory=WhisperConfig)
    ffmpeg: FFmpegConfig = Field(default_factory=FFmpegConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    candidates: CandidatesConfig = Field(default_factory=CandidatesConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    reframe: ReframeConfig = Field(default_factory=ReframeConfig)
    captions: CaptionsConfig = Field(default_factory=CaptionsConfig)
    layout: LayoutConfig = Field(default_factory=LayoutConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    # Runtime-only fields (not in YAML)
    _profile_name: str = "laptop_cpu"
    _profile_source: str = "auto"
    _overrides: Dict[str, str] = {}


# ---------------------------------------------------------------------------
# Deep merge helper
# ---------------------------------------------------------------------------

def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base; override wins on conflicts."""
    result = dict(base)
    for k, v in override.items():
        if k.startswith("_"):
            continue  # Skip profile metadata keys
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_config(
    profile_name: Optional[str] = None,
    project_name: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> tuple[ClipForgeConfig, str]:
    """
    Load and merge config. Returns (config, profile_name).
    Merge order: config.yaml < profile.yaml < project.json < cli_overrides
    """
    base = _load_yaml(ROOT / "config" / "config.yaml")

    # Determine profile
    if profile_name is None:
        from clipforge.hardware import detect_profile
        profile_name = detect_profile()

    profile_path = ROOT / "config" / "profiles" / f"{profile_name}.yaml"
    profile_data = _load_yaml(profile_path)

    merged = _deep_merge(base, profile_data)

    # Project overrides
    if project_name:
        import json
        proj_json = ROOT / "projects" / project_name / "project.json"
        if proj_json.exists():
            with open(proj_json, "r", encoding="utf-8") as f:
                proj_data = json.load(f)
            proj_overrides = proj_data.get("config_overrides", {})
            merged = _deep_merge(merged, proj_overrides)

    # CLI overrides (flat dot-notation not needed for phase 0)
    if cli_overrides:
        merged = _deep_merge(merged, cli_overrides)

    cfg = ClipForgeConfig.model_validate(merged)
    return cfg, profile_name


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def get_path(cfg: ClipForgeConfig, key: str) -> Path:
    """Return an absolute path for a paths.* key."""
    paths_dict = cfg.paths.model_dump()
    if key not in paths_dict:
        raise KeyError(f"Unknown path key: {key}")
    return resolve(paths_dict[key])


def find_tool_bin(
    cfg: ClipForgeConfig,
    tools_subdir: str,
    bin_subdir: str,
    names: List[str],
    allow_system_path: bool = True,
) -> Optional[Path]:
    """Find a provisioned binary under tools/<subdir>, then bin/<subdir>, then system PATH."""
    import shutil
    search_dirs = [
        resolve(cfg.paths.tools) / tools_subdir,
        resolve(cfg.paths.bin) / bin_subdir,
    ]
    for d in search_dirs:
        for name in names:
            p = d / name
            if p.exists() and p.is_file():
                return p
    if allow_system_path:
        for name in names:
            found = shutil.which(name)
            if found:
                return Path(found)
    return None
