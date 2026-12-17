from __future__ import annotations

import os
from typing import Any

import httpx

from frontend.models import ApiError, FinalAnswerDTO, PendingReviewDTO

_STATUS_MESSAGES: dict[int, str] = {
    400: "Maximum revision limit reached. Approve or edit the draft directly.",
    404: "Thread not found or no longer waiting for review.",
    422: "Input failed validation. Check character limits and required fields.",
    429: "Upstream rate limit hit. Wait a few seconds and retry.",
    502: "Upstream LLM provider returned a bad response. Retry shortly.",
    503: "Backend service or PostgreSQL checkpoint database is unavailable.",
    504: "Upstream LLM request timed out. Retry shortly.",
}


class ResearchApiClient:
    """Typed HTTP client for the FastAPI research and review endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_url = base_url or os.getenv("BACKEND_URL", "http://localhost:8000")
        self.base_url = resolved_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _client(self, timeout: float | None = None) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=timeout or self.timeout,
            transport=self._transport,
        )

    def check_ready(self) -> tuple[bool, str]:
        """Probe GET /ready with a short timeout so the UI never hangs."""
        try:
            with self._client(timeout=3.0) as client:
                resp = client.get("/ready")
            if resp.status_code == 200:
                return True, "Ready"
            return False, f"Degraded ({resp.status_code})"
        except httpx.HTTPError:
            return False, "Offline"

    def start_research(self, topic: str) -> tuple[PendingReviewDTO, str | None]:
        """Call POST /research and return the initial PendingReviewDTO."""
        data, req_id = self._request("POST", "/research", {"topic": topic})
        return PendingReviewDTO.from_dict(data), req_id

    def submit_review(
        self,
        thread_id: str,
        decision_type: str,
        edited_content: str | None = None,
        feedback: str | None = None,
    ) -> tuple[PendingReviewDTO | FinalAnswerDTO, str | None]:
        """Call POST /review/{thread_id} with approve, edit, or reject."""
        payload: dict[str, Any] = {"type": decision_type}
        if edited_content is not None:
            payload["edited_content"] = edited_content
        if feedback is not None:
            payload["feedback"] = feedback

        data, req_id = self._request("POST", f"/review/{thread_id}", payload)
        if data.get("status") == "complete":
            return FinalAnswerDTO.from_dict(data), req_id
        return PendingReviewDTO.from_dict(data), req_id

    def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None]:
        try:
            with self._client() as client:
                resp = client.request(method, path, json=json_body)
        except httpx.TimeoutException as exc:
            raise ApiError(504, _STATUS_MESSAGES[504]) from exc
        except httpx.ConnectError as exc:
            raise ApiError(503, _STATUS_MESSAGES[503]) from exc
        except httpx.HTTPError as exc:
            raise ApiError(502, f"Network error: {exc}") from exc

        req_id = resp.headers.get("X-Request-ID")
        if resp.status_code >= 400:
            detail = self._extract_detail(resp)
            fallback = _STATUS_MESSAGES.get(
                resp.status_code, f"Unexpected backend error ({resp.status_code})."
            )
            message = f"{fallback} ({detail})" if detail else fallback
            raise ApiError(resp.status_code, message, request_id=req_id)

        return resp.json(), req_id

    @staticmethod
    def _extract_detail(resp: httpx.Response) -> str:
        try:
            body = resp.json()
        except ValueError:
            return ""
        detail = body.get("detail")
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list) and detail:
            first = detail[0]
            if isinstance(first, dict) and "msg" in first:
                return str(first["msg"])
        return ""
