from unittest.mock import Mock, call

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from trust_agent.conversation import (
    ConversationExtraction,
    ConversationExtractionError,
    ConversationExtractionResult,
    ExtractedApplicationField,
    LLMConversationExtractor,
    UnresolvedNote,
)
from trust_agent.workflow import build_underwriting_graph


def conversation_state(message: str) -> dict:
    return {
        "application_id": "APP-CONVERSATION-001",
        "case_stage": "collecting_draft",
        "application": {
            "requested_amount": None,
            "term_months": None,
            "loan_purpose": None,
            "income_source_type": None,
            "employment_tenure_months": None,
            "monthly_income": None,
            "monthly_debt_payment": None,
        },
        "conversation": {
            "turns": [
                {
                    "turn_id": "turn-1",
                    "role": "user",
                    "content": message,
                }
            ],
            "pending_turn_id": "turn-1",
        },
    }


def complete_updates(monthly_income: int = 80_000) -> list[dict]:
    return [
        {
            "field_name": "requested_amount",
            "value": 200_000,
            "source_quote": "申請二十萬",
            "turn_id": "turn-1",
        },
        {
            "field_name": "term_months",
            "value": 24,
            "source_quote": "分二十四期",
            "turn_id": "turn-1",
        },
        {
            "field_name": "loan_purpose",
            "value": "進修",
            "source_quote": "拿來進修",
            "turn_id": "turn-1",
        },
        {
            "field_name": "income_source_type",
            "value": "salaried",
            "source_quote": "固定受僱",
            "turn_id": "turn-1",
        },
        {
            "field_name": "employment_tenure_months",
            "value": 18,
            "source_quote": "工作一年半",
            "turn_id": "turn-1",
        },
        {
            "field_name": "monthly_income",
            "value": monthly_income,
            "source_quote": f"月薪{monthly_income}",
            "turn_id": "turn-1",
        },
        {
            "field_name": "monthly_debt_payment",
            "value": 0,
            "source_quote": "沒有其他債務",
            "turn_id": "turn-1",
        },
        {
            "field_name": "employer_name",
            "value": "信任科技",
            "source_quote": "在信任科技任職",
            "turn_id": "turn-1",
        },
    ]


def updates_for_turn(updates: list[dict], turn_id: str) -> list[dict]:
    return [{**update, "turn_id": turn_id} for update in updates]


def test_conversation_draft_requires_confirmation_before_precheck() -> None:
    message = (
        "我想申請二十萬分二十四期拿來進修，目前固定受僱，"
        "在信任科技工作一年半，月薪八萬，沒有其他債務。"
    )
    extractor = Mock()
    extractor.extract.return_value = ConversationExtractionResult(
        updates=complete_updates(),
        warnings=[],
    )
    graph = build_underwriting_graph(
        InMemorySaver(),
        application_extractor=extractor,
    )
    config = {"configurable": {"thread_id": "conversation-confirmation"}}

    paused = graph.invoke(conversation_state(message), config=config)
    confirmation = paused["__interrupt__"][0].value

    assert confirmation["type"] == "application_confirmation"
    assert paused["application"]["requested_amount"] is None
    assert paused["draft"]["fields"]["requested_amount"]["value"] == (
        200_000
    )
    assert confirmation["fields"][0] == {
        "field": "requested_amount",
        "label": "申請金額",
        "value": "200,000 元",
    }
    displayed_fields = {
        item["field"]: item["value"] for item in confirmation["fields"]
    }
    assert displayed_fields["income_source_type"] == "固定受僱"
    assert displayed_fields["employment_tenure_months"] == "1 年 6 個月"

    result = graph.invoke(Command(resume="確認"), config=config)

    assert result["case_stage"] == "awaiting_human_review"
    assert result["draft"] is None
    assert result["application"]["monthly_income"] == 80_000
    assert result["assessment"]["recommendation"] == "preliminary_pass"
    assert result["field_evidence"]["monthly_income"]["evidence_ids"] == [
        "conversation:turn-1"
    ]
    assert result["conversation"]["turns"][-1]["content"] == "確認"


def test_correction_replaces_draft_and_updates_conversation_provenance() -> None:
    message = "我想申請二十萬，月薪八萬。"
    corrected_update = {
        "field_name": "monthly_income",
        "value": 75_000,
        "source_quote": "月收入改成七萬五",
        "turn_id": "turn-3",
    }
    extractor = Mock()
    extractor.extract.side_effect = [
        ConversationExtractionResult(
            updates=complete_updates(),
            warnings=[],
        ),
        ConversationExtractionResult(
            updates=[corrected_update],
            warnings=[],
        ),
    ]
    graph = build_underwriting_graph(
        InMemorySaver(),
        application_extractor=extractor,
    )
    config = {"configurable": {"thread_id": "conversation-correction"}}

    graph.invoke(conversation_state(message), config=config)
    corrected_pause = graph.invoke(
        Command(resume="月收入改成七萬五"),
        config=config,
    )

    assert corrected_pause["draft"]["fields"]["monthly_income"][
        "value"
    ] == 75_000
    assert corrected_pause["__interrupt__"][0].value["type"] == (
        "application_confirmation"
    )
    extractor.extract.assert_has_calls(
        [
            call(message, "turn-1", None),
            call("月收入改成七萬五", "turn-3", None),
        ]
    )

    result = graph.invoke(Command(resume="確認"), config=config)

    assert result["application"]["monthly_income"] == 75_000
    assert result["field_evidence"]["monthly_income"]["evidence_ids"] == [
        "conversation:turn-3"
    ]


def test_income_source_correction_removes_irrelevant_follow_up_fields() -> None:
    message = (
        "我想申請二十萬分二十四期拿來進修，目前固定受僱，"
        "在信任科技工作一年半，月薪八萬，沒有其他債務。"
    )
    extractor = Mock()
    extractor.extract.side_effect = [
        ConversationExtractionResult(
            updates=complete_updates(),
            warnings=[],
        ),
        ConversationExtractionResult(
            updates=[
                {
                    "field_name": "income_source_type",
                    "value": "self_employed",
                    "source_quote": "改成自營業",
                    "turn_id": "turn-3",
                },
                {
                    "field_name": "business_scope",
                    "value": "餐飲店",
                    "source_quote": "經營餐飲店",
                    "turn_id": "turn-3",
                },
                {
                    "field_name": "business_operating_months",
                    "value": 24,
                    "source_quote": "兩年",
                    "turn_id": "turn-3",
                },
            ],
            warnings=[],
        ),
    ]
    graph = build_underwriting_graph(
        InMemorySaver(),
        application_extractor=extractor,
    )
    config = {"configurable": {"thread_id": "income-source-correction"}}

    graph.invoke(conversation_state(message), config=config)
    corrected_pause = graph.invoke(
        Command(resume="收入來源改成自營業，我經營餐飲店兩年"),
        config=config,
    )

    assert "employer_name" not in corrected_pause["draft"]["fields"]
    assert corrected_pause["draft"]["fields"]["business_scope"][
        "value"
    ] == "餐飲店"

    result = graph.invoke(Command(resume="確認"), config=config)

    assert result["application"]["income_source_type"] == "self_employed"
    assert "employer_name" not in result["application"]
    assert "employer_name" not in result["field_evidence"]


def test_partial_conversation_asks_missing_field_before_confirmation() -> None:
    message = "我想申請二十萬分二十四期拿來進修，目前固定受僱。"
    initial_updates = complete_updates()[:4]
    remaining_updates = updates_for_turn(complete_updates()[4:], "turn-3")
    extractor = Mock()
    extractor.extract.side_effect = [
        ConversationExtractionResult(
            updates=initial_updates,
            warnings=[],
        ),
        ConversationExtractionResult(
            updates=remaining_updates,
            warnings=[],
        ),
    ]
    graph = build_underwriting_graph(
        InMemorySaver(),
        application_extractor=extractor,
    )
    config = {"configurable": {"thread_id": "conversation-missing-field"}}

    first_pause = graph.invoke(conversation_state(message), config=config)
    first_payload = first_pause["__interrupt__"][0].value

    assert first_payload["type"] == "draft_field_question"
    assert first_payload["field"] == "employment_tenure_months"

    confirmation_pause = graph.invoke(
        Command(
            resume=(
                "我在信任科技工作一年半，月薪八萬，沒有其他債務。"
            )
        ),
        config=config,
    )

    assert confirmation_pause["__interrupt__"][0].value["type"] == (
        "application_confirmation"
    )
    question_context = extractor.extract.call_args_list[1].args[2]
    assert question_context["target_field"] == "employment_tenure_months"


def test_extraction_warning_requires_clarification_before_confirmation() -> None:
    message = "我想申請二十萬，年資是16。"
    extractor = Mock()
    initial_updates = [
        update
        for update in complete_updates()
        if update["field_name"] != "employment_tenure_months"
    ]
    extractor.extract.side_effect = [
        ConversationExtractionResult(
            updates=initial_updates,
            warnings=["請確認工作年資 16 的單位是月或年"],
        ),
        ConversationExtractionResult(
            updates=[
                {
                    "field_name": "employment_tenure_months",
                    "value": 16,
                    "source_quote": "16 個月",
                    "turn_id": "turn-3",
                }
            ],
            warnings=[],
        ),
    ]
    graph = build_underwriting_graph(
        InMemorySaver(),
        application_extractor=extractor,
    )
    config = {"configurable": {"thread_id": "conversation-clarification"}}

    clarification_pause = graph.invoke(
        conversation_state(message),
        config=config,
    )
    clarification = clarification_pause["__interrupt__"][0].value

    assert clarification["type"] == "draft_clarification"
    assert "月或年" in clarification["question"]

    confirmation_pause = graph.invoke(
        Command(resume="是 16 個月"),
        config=config,
    )

    assert confirmation_pause["__interrupt__"][0].value["type"] == (
        "application_confirmation"
    )


def test_llm_conversation_extractor_validates_structured_fields() -> None:
    model = Mock()
    structured_model = Mock()
    model.with_structured_output.return_value = structured_model
    structured_model.invoke.return_value = ConversationExtraction(
        fields=[
            ExtractedApplicationField(
                field_name="requested_amount",
                normalized_text="200000",
                source_quote="想申請二十萬",
            ),
            ExtractedApplicationField(
                field_name="income_source_type",
                normalized_text="self_employed",
                source_quote="自己開餐廳",
            ),
        ],
        unresolved_notes=[],
    )
    extractor = LLMConversationExtractor(model)

    result = extractor.extract("我自己開餐廳，想申請二十萬", "turn-1")

    assert result.updates == [
        {
            "field_name": "requested_amount",
            "value": 200_000,
            "source_quote": "想申請二十萬",
            "turn_id": "turn-1",
        },
        {
            "field_name": "income_source_type",
            "value": "self_employed",
            "source_quote": "自己開餐廳",
            "turn_id": "turn-1",
        },
    ]
    model.with_structured_output.assert_called_once_with(
        ConversationExtraction,
        method="function_calling",
    )
    system_prompt = structured_model.invoke.call_args.args[0][0][1]
    assert "同一段使用者原文可以同時支持收入來源類型" in system_prompt
    assert "income_source_description=勞保退休金" in system_prompt


def test_llm_conversation_extractor_rejects_missing_structured_output() -> None:
    model = Mock()
    structured_model = Mock()
    model.with_structured_output.return_value = structured_model
    structured_model.invoke.return_value = None
    extractor = LLMConversationExtractor(model)

    with pytest.raises(
        ConversationExtractionError,
        match="模型服務暫時無法整理申請內容",
    ):
        extractor.extract("我想申請二十萬", "turn-1")


def test_conversation_extraction_failure_retries_the_same_turn() -> None:
    message = (
        "我想申請二十萬分二十四期拿來進修，目前固定受僱，"
        "在信任科技工作一年半，月薪八萬，沒有其他債務。"
    )
    extractor = Mock()
    extractor.extract.side_effect = [
        ConversationExtractionError("模型沒有回傳有效的結構化資料"),
        ConversationExtractionResult(
            updates=complete_updates(),
            warnings=[],
        ),
    ]
    graph = build_underwriting_graph(
        InMemorySaver(),
        application_extractor=extractor,
    )
    config = {"configurable": {"thread_id": "conversation-model-retry"}}

    retry_pause = graph.invoke(conversation_state(message), config=config)

    assert retry_pause["__interrupt__"][0].value["type"] == "model_retry"
    assert retry_pause["conversation"]["pending_turn_id"] == "turn-1"
    assert retry_pause["workflow_error"]["category"] == (
        "conversation_extraction"
    )

    confirmation_pause = graph.invoke(Command(resume="retry"), config=config)

    assert confirmation_pause["__interrupt__"][0].value["type"] == (
        "application_confirmation"
    )
    assert extractor.extract.call_args_list == [
        call(message, "turn-1", None),
        call(message, "turn-1", None),
    ]


def test_repeated_extraction_warnings_stop_after_clarification_limit() -> None:
    """模型每次都回報待釐清事項時，最多釐清兩輪，之後改問固定欄位問題。"""

    message = "我想申請二十萬，年資是16。"
    initial_updates = [
        update
        for update in complete_updates()
        if update["field_name"] != "employment_tenure_months"
    ]
    stuck = ConversationExtractionResult(
        updates=[], warnings=["請確認工作年資 16 的單位是月或年"]
    )
    extractor = Mock()
    extractor.extract.side_effect = [
        ConversationExtractionResult(
            updates=initial_updates, warnings=stuck.warnings
        ),
        stuck,
        stuck,
    ]
    graph = build_underwriting_graph(
        InMemorySaver(),
        application_extractor=extractor,
    )
    config = {"configurable": {"thread_id": "conversation-clarification-limit"}}

    first = graph.invoke(conversation_state(message), config=config)
    assert first["__interrupt__"][0].value["type"] == "draft_clarification"
    second = graph.invoke(Command(resume="以我前面說的為準"), config=config)
    assert second["__interrupt__"][0].value["type"] == "draft_clarification"
    third = graph.invoke(Command(resume="就跟剛剛一樣"), config=config)

    pause = third["__interrupt__"][0].value
    assert pause["type"] == "draft_field_question"
    assert pause["field"] == "employment_tenure_months"
    # 回覆釐清時，萃取器會收到剛才要釐清的事項。
    assert extractor.extract.call_args_list[1].kwargs == {
        "clarification_notes": stuck.warnings
    }


def test_draft_answer_falls_back_to_normalizer_for_asked_field() -> None:
    """模型把回答歸到相近欄位時，以正規化器補上正在詢問的欄位，不重複提問。"""

    initial_updates = [
        update
        for update in complete_updates()
        if update["field_name"] != "employment_tenure_months"
    ]
    extractor = Mock()
    extractor.extract.side_effect = [
        ConversationExtractionResult(updates=initial_updates, warnings=[]),
        ConversationExtractionResult(
            updates=[
                {
                    "field_name": "business_operating_months",
                    "value": 48,
                    "source_quote": "開店四年了",
                    "turn_id": "turn-3",
                }
            ],
            warnings=[],
        ),
    ]
    normalizer = Mock()
    normalizer.normalize.return_value = 48
    graph = build_underwriting_graph(
        InMemorySaver(),
        answer_normalizer=normalizer,
        application_extractor=extractor,
    )
    config = {"configurable": {"thread_id": "draft-normalizer-fallback"}}

    first = graph.invoke(conversation_state("我想申請二十萬"), config=config)
    assert first["__interrupt__"][0].value["field"] == "employment_tenure_months"
    second = graph.invoke(Command(resume="開店四年了"), config=config)

    assert second["__interrupt__"][0].value["type"] == "application_confirmation"
    normalizer.normalize.assert_called_once_with("employment_tenure_months", "開店四年了")


def test_llm_extractor_builds_clarification_text_with_field_labels() -> None:
    model = Mock()
    structured_model = Mock()
    model.with_structured_output.return_value = structured_model
    structured_model.invoke.return_value = ConversationExtraction(
        fields=[],
        unresolved_notes=[
            UnresolvedNote(field_name="monthly_income", reason="請提供一個平均的金額。"),
            UnresolvedNote(field_name=None, reason="請確認是否還有其他申請人。"),
        ],
    )

    result = LLMConversationExtractor(model).extract("大概四到五萬", "turn-3")

    assert result.warnings == ["平均月收入：請提供一個平均的金額。", "請確認是否還有其他申請人。"]
    assert result.warning_fields == ["monthly_income", None]


def test_missing_field_is_asked_directly_instead_of_clarified() -> None:
    """開場沒提金額時，即使模型回報待釐清，也改用固定欄位問題詢問。"""

    extractor = Mock()
    extractor.extract.return_value = ConversationExtractionResult(
        updates=[],
        warnings=["申請金額：您還沒有說明想借多少。"],
        warning_fields=["requested_amount"],
    )
    graph = build_underwriting_graph(InMemorySaver(), application_extractor=extractor)
    config = {"configurable": {"thread_id": "missing-not-clarified"}}

    pause = graph.invoke(conversation_state("想借點錢周轉"), config=config)

    payload = pause["__interrupt__"][0].value
    assert payload["type"] == "draft_field_question"
    assert payload["field"] == "requested_amount"


def test_vague_answer_to_asked_field_keeps_clarification() -> None:
    initial_updates = [
        update for update in complete_updates() if update["field_name"] != "monthly_income"
    ]
    extractor = Mock()
    extractor.extract.side_effect = [
        ConversationExtractionResult(updates=initial_updates, warnings=[]),
        ConversationExtractionResult(
            updates=[],
            warnings=["平均月收入：請提供一個平均的金額。"],
            warning_fields=["monthly_income"],
        ),
    ]
    normalizer = Mock()
    graph = build_underwriting_graph(
        InMemorySaver(), answer_normalizer=normalizer, application_extractor=extractor
    )
    config = {"configurable": {"thread_id": "vague-asked-field"}}

    first = graph.invoke(conversation_state("我想申請二十萬"), config=config)
    assert first["__interrupt__"][0].value["field"] == "monthly_income"
    second = graph.invoke(Command(resume="大概四到五萬"), config=config)

    payload = second["__interrupt__"][0].value
    assert payload["type"] == "draft_clarification"
    assert "平均月收入" in payload["question"]
    # 模糊回答不交給正規化器挑值。
    normalizer.normalize.assert_not_called()
