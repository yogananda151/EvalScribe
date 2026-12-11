"""Shared primitive types and enums across CV, NLP, and scoring modules."""

from enum import Enum
from pydantic import BaseModel, Field, model_validator


class ReviewStatus(str, Enum):
    """Workflow status for an answer, question score, or full script."""

    PENDING = "pending"
    AUTO_APPROVED = "auto_approved"
    NEEDS_REVIEW = "needs_review"
    FACULTY_APPROVED = "faculty_approved"


class BoundingBox(BaseModel):
    """Pixel bounding box in top-left/bottom-right image coordinates."""

    x1: int = Field(..., ge=0, description="Left X coordinate in pixels.")
    y1: int = Field(..., ge=0, description="Top Y coordinate in pixels.")
    x2: int = Field(..., gt=0, description="Right X coordinate in pixels.")
    y2: int = Field(..., gt=0, description="Bottom Y coordinate in pixels.")

    @model_validator(mode="after")
    def validate_geometry(self) -> "BoundingBox":
        if self.x2 <= self.x1:
            raise ValueError(f"BoundingBox requires x2 > x1 (got x1={self.x1}, x2={self.x2})")
        if self.y2 <= self.y1:
            raise ValueError(f"BoundingBox requires y2 > y1 (got y1={self.y1}, y2={self.y2})")
        return self

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1
