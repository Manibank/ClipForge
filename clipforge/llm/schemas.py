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
    # Phase B emotional / humor labels (optional so older cached judgments still load)
    primary_emotion: Optional[str] = Field(default=None, description="Emotion family, e.g. joy, anger")
    emotion_label: Optional[str] = Field(default=None, description="Specific emotion label, e.g. elated")
    intensity: int = Field(default=5, ge=1, le=10, description="Emotional intensity 1-10")
    humor_type: Optional[str] = Field(default=None, description="Humor concept, e.g. clutch, cringe")
    punchline_quote: Optional[str] = Field(default=None, description="Verbatim transcript quote of the payoff")
    gate_failed: bool = False
    hook_text: str = Field(default="", max_length=56, description="Hook title: max 8 words from transcript, burned at top for 2.5s")


class ContextCheck(BaseModel):
    complete: bool = True
    missing_setup: str = ""
    extend_start_s: float = 0.0
    extend_end_s: float = 0.0
    confidence: float = 1.0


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
