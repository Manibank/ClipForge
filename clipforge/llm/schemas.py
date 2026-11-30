"""
Pydantic schemas for Phase 2 Clip Judging and Vision.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ClipType = Literal["funny", "hype", "emotional", "tutorial", "opinion", "suspense"]


class ScoreBreakdown(BaseModel):
    hook: int = Field(ge=0, le=10, description="First 1-2s grabs attention")
    standalone: int = Field(ge=0, le=10, description="Makes sense without prior context")
    payoff: int = Field(ge=0, le=10, description="Punchline, reaction, or result")
    boundaries: int = Field(ge=0, le=10, description="Clean start and end on sentence/beat")


class ClipJudgment(BaseModel):
    candidate_id: str
    type: ClipType
    start: float
    end: float
    scores: ScoreBreakdown
    overall: float = 0.0
    title: str = Field(description="Short working title")
    reason: str = Field(description="One or two sentences justifying clip selection")
    needs_frames: bool = False


class VisionJudgment(BaseModel):
    visual_ok: bool = True
    facecam_present: bool = False
    facecam_region: Optional[Literal["top_left", "top_right", "bottom_left", "bottom_right"]] = None
    action_visible: bool = True
    framing_notes: str = ""
