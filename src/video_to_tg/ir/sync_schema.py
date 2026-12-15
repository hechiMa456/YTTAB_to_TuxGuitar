"""sync_points.json v1 schema (100% compatible with tg-to-video)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class SyncPoint(BaseModel):
    """A single unrolled beat synchronization point (960 PPQ)."""

    barIndex: int = Field(ge=0)
    displayBarNumber: int = Field(ge=1)
    beatIndex: int = Field(ge=0)
    tick: int = Field(ge=0)
    refTimeSec: float = Field(ge=0.0)
    audioTimeSec: float = Field(ge=0.0)
    bpm: float = Field(gt=0.0)
    x: float | None = None
    width: float | None = None


class SyncPointsFile(BaseModel):
    """Top-level sync_points.json v1 document."""

    version: int = 1
    sourceScore: str
    audioSource: str
    leadInSec: float = Field(default=0.0, ge=0.0)
    totalDurationSec: float = Field(ge=0.0)
    points: list[SyncPoint] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_monotonic(self) -> SyncPointsFile:
        for i in range(1, len(self.points)):
            prev = self.points[i - 1]
            cur = self.points[i]
            if cur.audioTimeSec < prev.audioTimeSec:
                raise ValueError(
                    f"sync_points must be monotonically non-decreasing in audioTimeSec "
                    f"(point {i}: {cur.audioTimeSec} < {prev.audioTimeSec})"
                )
            if cur.tick < prev.tick:
                raise ValueError(
                    f"sync_points must be monotonically non-decreasing in tick "
                    f"(point {i}: {cur.tick} < {prev.tick})"
                )
        return self

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Omit None optional fields (x, width) so output matches tg-to-video v1 spec cleanly
        out.write_text(
            self.model_dump_json(indent=2, exclude_none=True),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> SyncPointsFile:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
