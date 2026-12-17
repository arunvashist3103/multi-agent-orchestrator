from __future__ import annotations

import streamlit as st

from frontend.api_client import ResearchApiClient
from frontend.models import (
    ApiError,
    FinalAnswerDTO,
    PendingReviewDTO,
    SessionState,
    Stage,
)

SAMPLE_TOPICS = [
    "Recent advances in grid-scale battery storage",
    "Enterprise adoption of WebAssembly at the edge",
    "Solid-state EV battery commercialization timelines",
]

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F8FAFC;
    }
    .stepper-wrap {
        display: flex;
        gap: 12px;
        margin: 12px 0 24px 0;
    }
    .step-pill {
        flex: 1;
        padding: 10px 14px;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
        background: #FFFFFF;
        color: #64748B;
        font-weight: 600;
        font-size: 0.9rem;
        text-align: center;
    }
    .step-pill.active {
        border-color: #4F46E5;
        background: #EEF2FF;
        color: #3730A3;
    }
    .step-pill.done {
        border-color: #10B981;
        background: #ECFDF5;
        color: #065F46;
    }
    .card-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }
    .mono-badge {
        font-family: monospace;
        font-size: 0.82rem;
        background: #F1F5F9;
        padding: 3px 8px;
        border-radius: 5px;
        color: #0F172A;
    }
</style>
"""


def _get_state() -> SessionState:
    if "state" not in st.session_state:
        st.session_state["state"] = SessionState()
    return st.session_state["state"]


def _get_client() -> ResearchApiClient:
    if "api_client" not in st.session_state:
        st.session_state["api_client"] = ResearchApiClient()
    return st.session_state["api_client"]


def _render_stepper(current: Stage) -> None:
    steps = [
        (Stage.IDLE, "1. Research"),
        (Stage.PENDING_REVIEW, "2. Human Review"),
        (Stage.COMPLETE, "3. Final Deliverable"),
    ]
    order = {Stage.IDLE: 0, Stage.PENDING_REVIEW: 1, Stage.COMPLETE: 2}
    cur_idx = order[current]

    html_parts = ['<div class="stepper-wrap">']
    for stage, label in steps:
        idx = order[stage]
        css_class = "step-pill"
        if idx < cur_idx:
            css_class += " done"
        elif idx == cur_idx:
            css_class += " active"
        html_parts.append(f'<div class="{css_class}">{label}</div>')
    html_parts.append("</div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def _render_sidebar(state: SessionState, client: ResearchApiClient) -> None:
    with st.sidebar:
        st.subheader("System & Telemetry")
        is_ready, status_label = client.check_ready()
        if is_ready:
            st.success(f"Backend: {status_label}")
        else:
            st.error(f"Backend: {status_label}")

        if st.button("Refresh Health", use_container_width=True):
            st.rerun()

        st.divider()
        st.markdown("**Active Session**")
        st.markdown(
            f"Thread ID: <span class='mono-badge'>{state.thread_id or 'None'}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"Request ID: <span class='mono-badge'>{state.last_request_id or 'None'}</span>",
            unsafe_allow_html=True,
        )

        if state.stage != Stage.IDLE:
            total_redos = state.redo_count + state.redos_remaining
            st.markdown(
                f"Redos Used: **{state.redo_count} / {total_redos}** "
                f"({state.redos_remaining} remaining)"
            )

        st.divider()
        if st.button("Reset / New Thread", type="secondary", use_container_width=True):
            state.reset()
            st.rerun()


def _render_error(state: SessionState) -> None:
    if not state.last_error:
        return
    err = state.last_error
    req_suffix = f" | Request ID: `{err.request_id}`" if err.request_id else ""
    st.error(f"**HTTP {err.status_code}:** {err.user_message}{req_suffix}")


def _render_idle_stage(state: SessionState, client: ResearchApiClient) -> None:
    st.subheader("Step 1 of 3 — Define Research Topic")
    st.caption("Quick-start sample prompts:")
    cols = st.columns(len(SAMPLE_TOPICS))
    for idx, sample in enumerate(SAMPLE_TOPICS):
        if cols[idx].button(sample, key=f"sample_{idx}", use_container_width=True):
            state.topic = sample
            st.rerun()

    with st.form("research_form", clear_on_submit=False):
        topic_input = st.text_area(
            "Research Topic (3–500 characters)",
            value=state.topic,
            height=110,
            max_chars=500,
            placeholder="Enter a technical or business research topic...",
        )
        char_count = len(topic_input.strip())
        st.caption(f"Characters: {char_count} / 500 (minimum 3)")
        submitted = st.form_submit_button(
            "Run Researcher Agent",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        cleaned = topic_input.strip()
        state.topic = cleaned
        if len(cleaned) < 3:
            state.last_error = ApiError(422, "Topic must be at least 3 characters.")
            st.rerun()

        with st.status(
            "Researcher agent querying Tavily web search and synthesizing grounded bullets...",
            expanded=True,
        ):
            try:
                dto, req_id = client.start_research(cleaned)
                state.apply_pending_review(dto, req_id)
                st.rerun()
            except ApiError as exc:
                state.last_error = exc
                st.rerun()


def _render_review_stage(state: SessionState, client: ResearchApiClient) -> None:
    st.subheader("Step 2 of 3 — Review Grounded Research Notes")
    st.markdown(f"**Topic:** {state.topic}")

    st.markdown(
        f'<div class="card-box">{state.bullet_points.replace(chr(10), "<br>")}</div>',
        unsafe_allow_html=True,
    )

    tab_approve, tab_edit, tab_reject = st.tabs(
        ["Approve", "Edit Notes", "Reject & Refine"]
    )

    with tab_approve:
        st.write("Approve these grounded research notes as-is to generate the final summary.")
        if st.button(
            "Approve & Generate Deliverable",
            type="primary",
            use_container_width=True,
        ):
            _handle_review_submit(state, client, decision_type="approve")

    with tab_edit:
        with st.form("edit_form"):
            edited_text = st.text_area(
                "Edit Research Notes (20–5,000 characters)",
                value=state.bullet_points,
                height=200,
                max_chars=5000,
            )
            st.caption(f"Characters: {len(edited_text.strip())} / 5,000 (minimum 20)")
            edit_submitted = st.form_submit_button(
                "Save Edits & Generate Deliverable",
                type="primary",
                use_container_width=True,
            )
        if edit_submitted:
            cleaned_edit = edited_text.strip()
            if len(cleaned_edit) < 20:
                state.last_error = ApiError(
                    422, "Edited content must be at least 20 characters."
                )
                st.rerun()
            _handle_review_submit(
                state, client, decision_type="edit", edited_content=cleaned_edit
            )

    with tab_reject:
        if state.redos_remaining <= 0:
            st.info(
                "Maximum revision budget reached. Please approve or edit the notes directly."
            )
        else:
            with st.form("reject_form"):
                feedback_text = st.text_area(
                    "Feedback for Researcher Agent (10–1,000 characters)",
                    height=120,
                    max_chars=1000,
                    placeholder="Specify missing angles, exclusions, or facts to verify...",
                )
                st.caption(
                    f"Characters: {len(feedback_text.strip())} / 1,000 (minimum 10)"
                )
                reject_submitted = st.form_submit_button(
                    "Send Feedback for Re-Research",
                    type="primary",
                    use_container_width=True,
                )
            if reject_submitted:
                cleaned_fb = feedback_text.strip()
                if len(cleaned_fb) < 10:
                    state.last_error = ApiError(
                        422, "Rejection feedback must be at least 10 characters."
                    )
                    st.rerun()
                _handle_review_submit(
                    state, client, decision_type="reject", feedback=cleaned_fb
                )


def _handle_review_submit(
    state: SessionState,
    client: ResearchApiClient,
    decision_type: str,
    edited_content: str | None = None,
    feedback: str | None = None,
) -> None:
    if not state.thread_id:
        state.last_error = ApiError(404, "No active thread_id found.")
        st.rerun()

    spinner_msg = (
        "Researcher agent re-running search with your feedback..."
        if decision_type == "reject"
        else "Writer agent synthesizing final executive deliverable..."
    )
    with st.status(spinner_msg, expanded=True):
        try:
            result, req_id = client.submit_review(
                thread_id=state.thread_id,
                decision_type=decision_type,
                edited_content=edited_content,
                feedback=feedback,
            )
            if isinstance(result, FinalAnswerDTO):
                state.apply_final_answer(result, req_id)
            elif isinstance(result, PendingReviewDTO):
                state.apply_pending_review(result, req_id)
            st.rerun()
        except ApiError as exc:
            state.last_error = exc
            st.rerun()


def _render_complete_stage(state: SessionState) -> None:
    st.subheader("Step 3 of 3 — Final Executive Deliverable")
    st.markdown(f"**Topic:** {state.topic}")

    st.markdown(
        f'<div class="card-box">{state.final_answer}</div>',
        unsafe_allow_html=True,
    )

    with st.expander("View Approved Research Notes"):
        st.markdown(state.bullet_points)

    col1, col2 = st.columns(2)
    report_md = (
        f"# Research Summary: {state.topic}\n\n"
        f"## Executive Deliverable\n\n{state.final_answer}\n\n"
        f"## Grounded Research Notes\n\n{state.bullet_points}\n"
    )
    col1.download_button(
        "Download Markdown Report (.md)",
        data=report_md,
        file_name=f"research-{state.thread_id or 'report'}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    if col2.button("Start New Research", type="primary", use_container_width=True):
        state.reset()
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Multi-Agent Research & Writing Orchestrator",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    state = _get_state()
    client = _get_client()

    _render_sidebar(state, client)

    st.title("Multi-Agent Research & Writing Orchestrator")
    st.caption("Grounded web synthesis with checkpointed human-in-the-loop review")

    _render_stepper(state.stage)
    _render_error(state)

    if state.stage == Stage.IDLE:
        _render_idle_stage(state, client)
    elif state.stage == Stage.PENDING_REVIEW:
        _render_review_stage(state, client)
    elif state.stage == Stage.COMPLETE:
        _render_complete_stage(state)


if __name__ == "__main__":
    main()
