"""
Pydantic schemas for Phase 2 Clip Judging and Vision.
"""
from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ClipType = Literal["funny", "hype", "emotional", "tutorial", "opinion", "suspense"]
ClipCategory = Literal["quick_reaction", "action_clutch", "funny_setup", "story_explain"]


class ScoreBreakdown(BaseModel):
    hook: int = Field(ge=0, le=10, description="First 1-2s grabs attention")
    standalone: int = Field(ge=0, le=10, description="Makes sense without prior context")
    payoff: int = Field(ge=0, le=10, description="Punchline, reaction, or result")
    emotion: Optional[int] = Field(default=None, ge=0, le=10, description="Emotional intensity / energy")
    shareability: Optional[int] = Field(default=None, ge=0, le=10, description="Likelihood viewers share/rewatch")
    boundaries: int = Field(default=5, ge=0, le=10, description="Clean start and end on sentence/beat")


class ClipJudgment(BaseModel):
    candidate_id: str
    type: ClipType = "funny"
    clip_category: Optional[ClipCategory] = None
    start: float
    end: float
    scores: ScoreBreakdown
    overall: float = 0.0
    title: str = Field(description="Short working title")
    reason: str = Field(description="One or two sentences justifying clip selection, referencing transcript")
    needs_frames: bool = False
    fallback: bool = False


class TranscriptProposal(BaseModel):
    start: float
    end: float
    reason: str
    quote: str


class TranscriptProposalsResponse(BaseModel):
    proposals: List[TranscriptProposal] = Field(default_factory=list)


class VisionJudgment(BaseModel):
    visual_ok: bool = True
    facecam_present: bool = False
    facecam_region: Optional[Literal["top_left", "top_right", "bottom_left", "bottom_right"]] = None
    action_visible: bool = True
    framing_notes: str = ""
