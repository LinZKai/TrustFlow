from trust_agent.progress import APPLICATION_STEPS, application_progress, contact_note


def states(status):
    return [step.state for step in application_progress(status)]


def test_every_status_has_exactly_one_current_step_in_order() -> None:
    for status in (
        "awaiting_applicant_input",
        "awaiting_system_retry",
        "awaiting_human_review",
        "completed",
    ):
        result = states(status)
        assert len(result) == len(APPLICATION_STEPS)
        assert result.count("current") == 1
        current = result.index("current")
        assert all(state == "done" for state in result[:current])
        assert all(state == "upcoming" for state in result[current + 1 :])


def test_after_submission_waits_for_reviewer_without_guessing_later_steps() -> None:
    assert states("awaiting_human_review")[:3] == ["done", "current", "upcoming"]
    # 系統不知道審核後的進度，不能把審核或撥款標成已完成。
    assert states("completed") == states("awaiting_human_review")


def test_progress_text_promises_no_timeline_or_outcome() -> None:
    text = "".join(title + description for _, title, description in APPLICATION_STEPS)
    for promise in ("工作天", "小時內", "保證", "一定會核准", "已核准"):
        assert promise not in text
    assert contact_note("APP-1", "awaiting_applicant_input") is None
    assert "APP-1" in contact_note("APP-1", "awaiting_human_review")
