from copy import deepcopy
from unittest.mock import Mock, call

from langgraph.checkpoint.memory import InMemorySaver

from trust_agent.contracts import StartApplicationRequest
from trust_agent.scenarios import SCENARIOS
from trust_agent.service import UnderwritingService


def test_service_starts_and_resumes_case_through_one_entry_point() -> None:
    repository = Mock()
    service = UnderwritingService.create(
        InMemorySaver(),
        case_repository=repository,
    )
    thread_id = "service-resume"

    first_pause = service.start_case(
        deepcopy(SCENARIOS["missing"]),
        thread_id,
    )
    second_pause = service.resume_case(thread_id, "55000")

    assert first_pause["__interrupt__"][0].value["field"] == "monthly_income"
    assert second_pause["application"]["monthly_income"] == 55_000
    assert second_pause["__interrupt__"][0].value["field"] == (
        "monthly_debt_payment"
    )
    assert repository.save_case.call_args_list == [
        call(first_pause, thread_id),
        call(second_pause, thread_id),
    ]


def test_service_exposes_checkpoint_and_business_case_queries() -> None:
    repository = Mock()
    repository.get_case.return_value = {"application_id": "APP-2026-0001"}
    service = UnderwritingService.create(
        InMemorySaver(),
        case_repository=repository,
    )
    thread_id = "service-query"

    service.start_case(deepcopy(SCENARIOS["pass"]), thread_id)
    snapshot = service.get_workflow_snapshot(thread_id)
    case = service.get_case("APP-2026-0001")

    assert snapshot.values["application_id"] == "APP-2026-0001"
    assert not snapshot.next
    assert case == {"application_id": "APP-2026-0001"}
    repository.get_case.assert_called_once_with("APP-2026-0001")


def test_application_contract_hides_graph_interrupt_details() -> None:
    service = UnderwritingService.create(InMemorySaver())
    request = StartApplicationRequest(
        known_application=SCENARIOS["missing"]["application"],
        application_id="APP-CONTRACT-001",
        thread_id="thread-contract-001",
    )

    first_result = service.start_application(request)
    second_result = service.continue_application(
        first_result.thread_id,
        "55000",
    )

    assert first_result.application_id == "APP-CONTRACT-001"
    assert first_result.status == "awaiting_applicant_input"
    assert first_result.prompt is not None
    assert first_result.prompt.prompt_type == "field_question"
    assert first_result.prompt.target_field == "monthly_income"
    assert second_result.application["monthly_income"] == 55_000
    assert second_result.prompt is not None
    assert second_result.prompt.target_field == "monthly_debt_payment"


def test_complete_application_contract_returns_human_review_status() -> None:
    service = UnderwritingService.create(InMemorySaver())

    result = service.start_application(
        StartApplicationRequest(
            known_application=SCENARIOS["pass"]["application"],
            application_id="APP-CONTRACT-002",
            thread_id="thread-contract-002",
        )
    )

    assert result.status == "awaiting_human_review"
    assert result.case_stage == "awaiting_human_review"
    assert result.prompt is None
    assert result.assessment is not None
    assert result.assessment["recommendation"] == "preliminary_pass"


def test_application_id_resolves_thread_after_service_restart() -> None:
    checkpointer = InMemorySaver()
    first_repository = Mock()
    first_service = UnderwritingService.create(
        checkpointer,
        case_repository=first_repository,
    )
    first_service.start_application(
        StartApplicationRequest(
            known_application=SCENARIOS["missing"]["application"],
            application_id="APP-RESTART-001",
            thread_id="thread-restart-001",
        )
    )

    second_repository = Mock()
    second_repository.get_case.return_value = {
        "application_id": "APP-RESTART-001",
        "thread_id": "thread-restart-001",
    }
    second_service = UnderwritingService.create(
        checkpointer,
        case_repository=second_repository,
    )

    restored = second_service.get_application_by_id("APP-RESTART-001")

    assert restored.thread_id == "thread-restart-001"
    assert restored.prompt is not None
    assert restored.prompt.target_field == "monthly_income"
    second_repository.get_case.assert_called_once_with("APP-RESTART-001")
