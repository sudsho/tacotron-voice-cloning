"""pydantic request/response models for the tts api."""
from typing import Optional

from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500,
                      description="text to synthesize")
    denoiser_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: Optional[int] = None


class TTSMetaResponse(BaseModel):
    sample_rate: int
    duration_sec: float
    n_frames: int


class HealthResponse(BaseModel):
    status: str
    device: str
    checkpoint_loaded: bool
