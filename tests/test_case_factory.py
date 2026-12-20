import pytest

from trust_agent.case_factory import (
    create_application_identifiers,
    create_initial_state,
)
from trust_agent.contracts import StartApplicationRequest


def test_factory_builds_conversational_state_from_external_request() -> None:
    request = StartApplicationRequest(
        initial_message="  我想申請二十萬元進修  ",
        known_application={"monthly_income": 80_000},
        application_id="APP-FACTORY-001",
        thread_id="thread-factory-001",
    )

    application_id, thread_id = create_application_identifiers(request)
    state = create_initial_state(request, application_id)

    assert application_id == "APP-FACTORY-001"
    assert thread_id == "thread-factory-001"
    assert state["case_stage"] == "collecting_draft"
    assert state["application"]["monthly_income"] == 80_000
    assert state["application"]["requested_amount"] is None
    assert state["conversation"] == {
        "turns": [
            {
                "turn_id": "turn-1",
                "role": "user",
                "content": "我想申請二十萬元進修",
            }
        ],
        "pending_turn_id": "turn-1",
    }


def test_factory_starts_structured_case_without_conversation() -> None:
    request = StartApplicationRequest(
        known_application={"requested_amount": 200_000},
        application_id="APP-FACTORY-002",
    )

    state = create_initial_state(request, "APP-FACTORY-002")

    assert state["case_stage"] == "collecting_missing_fields"
    assert "conversation" not in state


def test_factory_normalizes_known_values_at_the_boundary() -> None:
    request = StartApplicationRequest(
        known_application={
            "requested_amount": "200,000",
            "income_source_type": "固定受僱",
        },
    )

    state = create_initial_state(request, "APP-FACTORY-003")

    assert state["application"]["requested_amount"] == 200_000
    assert state["application"]["income_source_type"] == "salaried"


def test_factory_rejects_unknown_fields_at_runtime() -> None:
    request = StartApplicationRequest(
        known_application={"unknown_field": "value"},  # type: ignore[dict-item]
    )

    with pytest.raises(ValueError, match="unknown_field"):
        create_initial_state(request, "APP-FACTORY-004")
