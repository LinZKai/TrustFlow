from copy import deepcopy
from unittest.mock import Mock, call

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from trust_agent.answer_normalizers import AnswerNormalizationError
from trust_agent.scenarios import SCENARIOS
from trust_agent.workflow import build_underwriting_graph


def build_graph_and_config(thread_id: str):
    graph = build_underwriting_graph(InMemorySaver())
    config = {"configurable": {"thread_id": thread_id}}
    return graph, config


def test_complete_application_can_receive_preliminary_pass() -> None:
    graph, config = build_graph_and_config("complete-application")
    result = graph.invoke(deepcopy(SCENARIOS["pass"]), config=config)

    assessment = result["assessment"]
    assert assessment["recommendation"] == "preliminary_pass"
    assert assessment["data_readiness"] == "unverified"
    # 申請金額、期數、用途是申請條件，不列入待驗證資料。
    assert len(assessment["fields_requiring_verification"]) == 5
    assert "requested_amount" not in assessment["fields_requiring_verification"]
    assert "資料驗證狀態：尚未驗證" in assessment["report_text"]
    assert "AI 初步預審報告" in assessment["report_text"]
    assert result["case_stage"] == "awaiting_human_review"


def test_missing_application_pauses_and_resumes_until_complete() -> None:
    graph, config = build_graph_and_config("missing-application")

    first_pause = graph.invoke(deepcopy(SCENARIOS["missing"]), config=config)
    first_question = first_pause["__interrupt__"][0].value

    assert first_question["field"] == "monthly_income"
    assert "月收入" in first_question["question"]

    second_pause = graph.invoke(Command(resume="55,000"), config=config)
    second_question = second_pause["__interrupt__"][0].value

    assert second_pause["application"]["monthly_income"] == 55_000
    assert second_question["field"] == "monthly_debt_payment"

    result = graph.invoke(Command(resume="10000"), config=config)

    assert "__interrupt__" not in result
    assert result["application"]["monthly_income"] == 55_000
    assert result["application"]["monthly_debt_payment"] == 10_000
    assert result["field_evidence"]["monthly_income"] == {
        "source": "customer_declared",
        "verification_status": "unverified",
        "observed_at": None,
        "evidence_ids": ["conversation:turn-2"],
    }
    assert result["assessment"]["recommendation"] == "preliminary_pass"


def test_invalid_answer_returns_validation_error_and_asks_again() -> None:
    graph, config = build_graph_and_config("invalid-answer")

    graph.invoke(deepcopy(SCENARIOS["missing"]), config=config)
    retry = graph.invoke(Command(resume="五萬五"), config=config)
    retry_question = retry["__interrupt__"][0].value

    assert retry_question["field"] == "monthly_income"
    assert retry_question["error"] == "請輸入整數，例如 55000"

    next_pause = graph.invoke(Command(resume="55000"), config=config)
    assert next_pause["application"]["monthly_income"] == 55_000
    assert next_pause["__interrupt__"][0].value["field"] == "monthly_debt_payment"


def test_injected_normalizer_handles_natural_language_inside_graph() -> None:
    normalizer = Mock()
    normalizer.normalize.side_effect = [55_000, 10_000]
    graph = build_underwriting_graph(
        InMemorySaver(),
        answer_normalizer=normalizer,
    )
    config = {"configurable": {"thread_id": "natural-language-answer"}}

    graph.invoke(deepcopy(SCENARIOS["missing"]), config=config)
    second_pause = graph.invoke(
        Command(resume="底薪加津貼大約五萬五"),
        config=config,
    )
    result = graph.invoke(Command(resume="每個月大約一萬"), config=config)

    assert second_pause["application"]["monthly_income"] == 55_000
    assert result["application"]["monthly_debt_payment"] == 10_000
    assert result["assessment"]["recommendation"] == "preliminary_pass"
    assert normalizer.normalize.call_args_list == [
        call("monthly_income", "底薪加津貼大約五萬五"),
        call("monthly_debt_payment", "每個月大約一萬"),
    ]


def test_verified_bank_record_is_preserved_and_reported_as_partial() -> None:
    initial_state = deepcopy(SCENARIOS["pass"])
    initial_state["field_evidence"] = {
        "monthly_income": {
            "source": "bank_record",
            "verification_status": "verified",
            "observed_at": "2026-10-31",
            "evidence_ids": ["BANK-INCOME-001"],
        }
    }
    graph, config = build_graph_and_config("partially-verified")

    result = graph.invoke(initial_state, config=config)

    assert result["assessment"]["data_readiness"] == "partially_verified"
    assert "monthly_income" not in result["assessment"][
        "fields_requiring_verification"
    ]
    assert result["field_evidence"]["monthly_income"]["source"] == "bank_record"
    assert "資料驗證狀態：部分資料已驗證" in result["assessment"][
        "report_text"
    ]


def test_model_failure_pauses_and_retries_the_same_answer() -> None:
    normalizer = Mock()
    normalizer.normalize.side_effect = [
        AnswerNormalizationError("模型服務暫時無法處理回答"),
        55_000,
        10_000,
    ]
    graph = build_underwriting_graph(
        InMemorySaver(),
        answer_normalizer=normalizer,
    )
    config = {"configurable": {"thread_id": "model-retry"}}

    graph.invoke(deepcopy(SCENARIOS["missing"]), config=config)
    retry_pause = graph.invoke(
        Command(resume="底薪加津貼大約五萬五"),
        config=config,
    )
    retry_payload = retry_pause["__interrupt__"][0].value

    assert retry_payload["type"] == "model_retry"
    assert retry_pause["interview"]["pending_answer"] == (
        "底薪加津貼大約五萬五"
    )
    assert retry_pause["workflow_error"]["category"] == (
        "answer_normalization"
    )

    second_question = graph.invoke(Command(resume="retry"), config=config)

    assert second_question["application"]["monthly_income"] == 55_000
    assert second_question["workflow_error"] is None
    assert second_question["__interrupt__"][0].value["field"] == (
        "monthly_debt_payment"
    )

    result = graph.invoke(Command(resume="每個月大約一萬"), config=config)

    assert result["application"]["monthly_debt_payment"] == 10_000
    assert result["assessment"]["recommendation"] == "preliminary_pass"
    assert normalizer.normalize.call_args_list == [
        call("monthly_income", "底薪加津貼大約五萬五"),
        call("monthly_income", "底薪加津貼大約五萬五"),
        call("monthly_debt_payment", "每個月大約一萬"),
    ]


def test_application_matching_decline_rules_is_explained() -> None:
    graph, config = build_graph_and_config("declined-application")
    result = graph.invoke(deepcopy(SCENARIOS["decline"]), config=config)

    assert result["assessment"]["recommendation"] == "preliminary_decline"
    assert len(result["assessment"]["rule_findings"]) == 2
    assert "500,000" in result["assessment"]["report_text"]
    assert "50%" in result["assessment"]["report_text"]


def test_self_employed_applicant_receives_deterministic_follow_up_questions() -> None:
    graph, config = build_graph_and_config("self-employed-questions")
    initial_state = deepcopy(SCENARIOS["adaptive"])

    first_pause = graph.invoke(initial_state, config=config)
    income_question = first_pause["__interrupt__"][0].value

    assert income_question["code"] == "CORE_INCOME_SOURCE_TYPE"
    assert income_question["kind"] == "core"
    assert income_question["reason"]
    assert income_question["trigger_code"] == "MISSING_REQUIRED_FIELD"

    business_pause = graph.invoke(Command(resume="自營業"), config=config)
    business_question = business_pause["__interrupt__"][0].value

    assert business_pause["application"]["income_source_type"] == (
        "self_employed"
    )
    assert business_question["code"] == "SELF_EMPLOYED_BUSINESS_SCOPE"
    assert business_question["field"] == "business_scope"
    assert business_question["trigger_code"] == "INCOME_SOURCE_SELF_EMPLOYED"

    duration_pause = graph.invoke(Command(resume="餐飲服務"), config=config)
    duration_question = duration_pause["__interrupt__"][0].value

    assert duration_question["code"] == "SELF_EMPLOYED_OPERATING_MONTHS"
    assert duration_question["field"] == "business_operating_months"

    result = graph.invoke(Command(resume="20"), config=config)

    assert "__interrupt__" not in result
    assert result["application"]["business_scope"] == "餐飲服務"
    assert result["application"]["business_operating_months"] == 20
    assert result["interview"]["current_question"] is None
    asked_question_codes = [
        turn["question_code"]
        for turn in result["conversation"]["turns"]
        if turn["role"] == "assistant" and "question_code" in turn
    ]
    assert asked_question_codes == [
        "CORE_INCOME_SOURCE_TYPE",
        "SELF_EMPLOYED_BUSINESS_SCOPE",
        "SELF_EMPLOYED_OPERATING_MONTHS",
    ]

