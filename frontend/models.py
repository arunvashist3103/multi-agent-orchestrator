from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Stage(str, Enum):
    """Deterministic UI stages mirroring the backend HITL workflow."""

    IDLE = "idle"
    PENDING_REVIEW = "pending_review"
    COMPLETE = "complete"


@dataclass(frozen=True)
class PendingReviewDTO:
    """Data returned by POST /research or a rejected POST /review/{thread_id}."""

    thread_id: str
    status: str
    bullet_points: str
    redo_count_so_far: int
    redos_remaining: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PendingReviewDTO:
        return cls(
            thread_id=str(payload["thread_id"]),
            status=str(payload["status"]),
            bullet_points=str(payload["bullet_points"]),
            redo_count_so_far=int(payload["redo_count_so_far"]),
            redos_remaining=int(payload["redos_remaining"]),
        )


@dataclass(frozen=True)
class FinalAnswerDTO:
    """Data returned by POST /review/{thread_id} when approved or edited."""

    thread_id: str
    status: str
    final_answer: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FinalAnswerDTO:
        return cls(
            thread_id=str(payload["thread_id"]),
            status=str(payload["status"]),
            final_answer=str(payload["final_answer"]),
        )


class ApiError(Exception):
    """Normalized HTTP or network error raised by ResearchApiClient."""

    def __init__(
        self,
        status_code: int,
        user_message: str,
        request_id: str | None = None,
    ) -> None:
        super().__init__(user_message)
        self.status_code = status_code
        self.user_message = user_message
        self.request_id = request_id


@dataclass
class SessionState:
    """Single source of truth stored in st.session_state['state']."""

    stage: Stage = Stage.IDLE
    thread_id: str | None = None
    topic: str = ""
    bullet_points: str = ""
    redo_count: int = 0
    redos_remaining: int = 0
    final_answer: str = ""
    last_request_id: str | None = None
    last_error: ApiError | None = None
    is_submitting: bool = False

    def apply_pending_review(
        self, dto: PendingReviewDTO, request_id: str | None
    ) -> None:
        self.stage = Stage.PENDING_REVIEW
        self.thread_id = dto.thread_id
        self.bullet_points = dto.bullet_points
        self.redo_count = dto.redo_count_so_far
        self.redos_remaining = dto.redos_remaining
        self.last_request_id = request_id
        self.last_error = None
        self.is_submitting = False

    def apply_final_answer(
        self, dto: FinalAnswerDTO, request_id: str | None
    ) -> None:
        self.stage = Stage.COMPLETE
        self.thread_id = dto.thread_id
        self.final_answer = dto.final_answer
        self.last_request_id = request_id
        self.last_error = None
        self.is_submitting = False

    def reset(self) -> None:
        self.stage = Stage.IDLE
        self.thread_id = None
        self.topic = ""
        self.bullet_points = ""
        self.redo_count = 0
        self.redos_remaining = 0
        self.final_answer = ""
        self.last_request_id = None
        self.last_error = None
        self.is_submitting = False
