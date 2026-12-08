"""Response schemas for the analysis API (mirror research.inference.analyze.Analysis)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DetectorOut(BaseModel):
    name: str = Field(description="aasist5, aasist or rawnet2")
    threshold: float
    threshold_source: str = Field(description="committed results file the threshold comes from")
    window_scores: list[float] = Field(description="higher = more likely bona fide")
    file_score: float = Field(
        description="median of window scores (files) or mean of the last 5 (live updates)"
    )
    above_threshold: bool = Field(description="true = looks bona fide to this detector")
    file_llr: float | None = Field(
        default=None,
        description="calibrated log-likelihood ratio, bona fide vs spoof (calibrated detectors)",
    )
    vote: str | None = Field(default=None, description="genuine | synthetic | inconclusive")


class SpeakerOut(BaseModel):
    references: list[str]
    cosine: float
    threshold: float
    threshold_source: str
    match: bool


class ChannelOut(BaseModel):
    band: str = Field(description="wideband | narrowband (phone-like, nothing above 4 kHz)")
    high_band_db: float | None = Field(
        description="4.5-7.5 kHz vs 0.3-3.4 kHz power density, median over windows"
    )
    threshold_db: float | None = Field(description="below this the recording is narrowband")
    threshold_source: str


class ContextFeatureOut(BaseModel):
    key: str = Field(description="duration_s | lufs | sil_ratio")
    label: str
    unit: str
    value: float | None = Field(description="this recording, as uploaded (before level correction)")
    position: str = Field(description="in_range | below | above the real clips' 1..99 % range")
    edges: list[float] = Field(description="histogram bin edges")
    real: list[float] = Field(description="share of real calibration clips per bin")
    fake: list[float] = Field(description="share of fake calibration clips per bin")
    real_range: list[float] = Field(description="1st and 99th percentile of the real clips")
    band_rule_eer_percent: float = Field(
        description="how well this feature alone separates real from fake (50 = not at all)"
    )


class ContextOut(BaseModel):
    source: str
    n: dict[str, int]
    features: list[ContextFeatureOut]


class AnalysisOut(BaseModel):
    path: str = Field(description="uploaded file name")
    duration_s: float
    original_sample_rate: int
    original_channels: int
    processing: list[str]
    windows: list[tuple[float, float]]
    detectors: list[DetectorOut]
    verdict: str = Field(description="likely genuine | likely synthetic | inconclusive")
    speaker: SpeakerOut | None = None
    caveats: list[str]
    channel: ChannelOut | None = Field(
        default=None, description="which calibration was used (wideband or narrowband)"
    )
    context: ContextOut | None = Field(
        default=None, description="trivial features vs the calibration data; not in the verdict"
    )
    elapsed_s: float


class HealthOut(BaseModel):
    status: str
    models_loaded: bool
    detectors: list[str]
    max_upload_mb: float
    max_duration_s: float
    ffmpeg_available: bool
    disclaimer: str
