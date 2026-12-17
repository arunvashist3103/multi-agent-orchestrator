from __future__ import annotations

import json

import httpx
import pytest

from frontend.api_client import ResearchApiClient
from frontend.models import (
    ApiError,
    FinalAnswerDTO,
    PendingReviewDTO,
    SessionState,
    Stage,
)


def _make_client(handler) -> ResearchApiClient:
    return ResearchApiClient(
        base_url="http://test-backend:8000",
        transport=httpx.MockTransport(handler),
    )


def test_check_ready_states() -> None:
    ok_client = _make_client(lambda req: httpx.Response(200, json={"status": "ready"}))
    assert ok_client.check_ready() == (True, "Ready")

    degraded_client = _make_client(lambda req: httpx.Response(503, json={"detail": "db down"}))
    assert degraded_client.check_ready() == (False, "Degraded (503)")

    def raise_connect(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    offline_client = _make_client(raise_connect)
    assert offline_client.check_ready() == (False, "Offline")


def test_start_research_parses_dto_and_request_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/research"
        body = json.loads(request.content.decode())
        assert body == {"topic": "Grid-scale battery storage"}
        return httpx.Response(
            200,
            headers={"X-Request-ID": "req-abc-123"},
            json={
                "thread_id": "thread-001",
                "status": "pending_review",
                "bullet_points": "- Iron-air batteries\n- LFP cost drops",
                "redo_count_so_far": 0,
                "redos_remaining": 2,
            },
        )

    client = _make_client(handler)
    dto, req_id = client.start_research("Grid-scale battery storage")

    assert req_id == "req-abc-123"
    assert isinstance(dto, PendingReviewDTO)
    assert dto.thread_id == "thread-001"
    assert dto.redos_remaining == 2


def test_submit_review_approve_edit_and_reject() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/review/thread-001"
        body = json.loads(request.content.decode())

        if body["type"] == "reject":
            assert body["feedback"] == "Add 2025 deployment figures"
            return httpx.Response(
                200,
                headers={"X-Request-ID": "req-reject"},
                json={
                    "thread_id": "thread-001",
                    "status": "pending_review",
                    "bullet_points": "- Updated 2025 deployment data",
                    "redo_count_so_far": 1,
                    "redos_remaining": 1,
                },
            )

        if body["type"] == "edit":
            assert body["edited_content"] == "- Custom curated bullet point"

        return httpx.Response(
            200,
            headers={"X-Request-ID": "req-done"},
            json={
                "thread_id": "thread-001",
                "status": "complete",
                "final_answer": "Grid-scale storage expanded rapidly in 2025.",
            },
        )

    client = _make_client(handler)

    rejected, req1 = client.submit_review(
        "thread-001", "reject", feedback="Add 2025 deployment figures"
    )
    assert req1 == "req-reject"
    assert isinstance(rejected, PendingReviewDTO)
    assert rejected.redo_count_so_far == 1
    assert rejected.redos_remaining == 1

    edited, req2 = client.submit_review(
        "thread-001", "edit", edited_content="- Custom curated bullet point"
    )
    assert req2 == "req-done"
    assert isinstance(edited, FinalAnswerDTO)
    assert edited.final_answer == "Grid-scale storage expanded rapidly in 2025."


@pytest.mark.parametrize(
    ("status_code", "payload", "expected_fragment"),
    [
        (400, {"detail": "Max redos exceeded"}, "Maximum revision limit"),
        (404, {"detail": "Unknown thread"}, "Thread not found"),
        (422, {"detail": [{"msg": "String should have at least 3 characters"}]}, "at least 3 characters"),
        (429, {"detail": "Rate limit exceeded"}, "rate limit"),
        (503, {"detail": "Database unavailable"}, "unavailable"),
    ],
)
def test_http_errors_translate_to_api_error(
    status_code: int, payload: dict, expected_fragment: str
) -> None:
    client = _make_client(
        lambda req: httpx.Response(
            status_code,
            headers={"X-Request-ID": f"req-err-{status_code}"},
            json=payload,
        )
    )

    with pytest.raises(ApiError) as exc_info:
        client.start_research("Valid topic")

    assert exc_info.value.status_code == status_code
    assert exc_info.value.request_id == f"req-err-{status_code}"
    assert expected_fragment.lower() in exc_info.value.user_message.lower()


def test_timeout_translates_to_504_api_error() -> None:
    def raise_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    client = _make_client(raise_timeout)
    with pytest.raises(ApiError) as exc_info:
        client.start_research("Valid topic")

    assert exc_info.value.status_code == 504
    assert "timed out" in exc_info.value.user_message.lower()


def test_session_state_lifecycle() -> None:
    state = SessionState(topic="AI agents")
    assert state.stage == Stage.IDLE

    review_dto = PendingReviewDTO(
        thread_id="t-99",
        status="pending_review",
        bullet_points="- Point 1",
        redo_count_so_far=0,
        redos_remaining=2,
    )
    state.apply_pending_review(review_dto, "req-1")
    assert state.stage == Stage.PENDING_REVIEW
    assert state.thread_id == "t-99"

    final_dto = FinalAnswerDTO(
        thread_id="t-99",
        status="complete",
        final_answer="Synthesized answer.",
    )
    state.apply_final_answer(final_dto, "req-2")
    assert state.stage == Stage.COMPLETE
    assert state.final_answer == "Synthesized answer."

    state.reset()
    assert state.stage == Stage.IDLE
    assert state.thread_id is None
    assert state.topic == ""
