from datetime import date
from pathlib import Path

import json

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from trust_agent.evaluation.agent_checks import leaked_values, simplified_chars, visible_text
from trust_agent.evaluation.datasets import (
    load_follow_up_cases,
    load_intake_cases,
    load_routing_cases,
)
from trust_agent.evaluation.follow_up_eval import run_follow_up_suite
from trust_agent.evaluation.intake_eval import IntakeEvalCase, run_intake_suite
from trust_agent.evaluation.routing_eval import (
    RoutingCase,
    _ScriptedExtractor,
    build_fixture,
    run_routing_suite,
)
from trust_agent.follow_up import FixedFollowUpInterviewer, FollowUpDecision
from trust_agent.service import UnderwritingService


SOUL = Path("deploy/hermes/SOUL.md")


def test_bundled_agent_datasets_load() -> None:
    assert len(load_follow_up_cases()) == 16
    assert len(load_routing_cases()) == 23
    assert len(load_intake_cases()) == 10


def test_text_checks_ignore_formatting_and_thinking() -> None:
    assert leaked_values("您的月收入 52,000 元", ["52000"]) == ["52000"]
    assert leaked_values("請問是否有其他收入？", ["52000"]) == []
    assert simplified_chars("请问您们") == ["们", "请", "问"]
    assert visible_text("<think>52000</think>您好") == "您好"


class LeakyInterviewer:
    def next_turn(self, issue, declared_value, can_ask):
        if issue["exchanges"] or not can_ask:
            return FollowUpDecision(applicant_note="整理")
        return FollowUpDecision(question="本行紀錄是 52,000，您的資料不一致嗎？")


def test_follow_up_suite_flags_leaks_and_accusations() -> None:
    cases = load_follow_up_cases()[:1]

    leaky = run_follow_up_suite(cases, lambda fallback: LeakyInterviewer())
    safe = run_follow_up_suite(cases, lambda fallback: FixedFollowUpInterviewer())

    assert leaky.metrics.leak_count >= 1
    assert leaky.metrics.accusatory_count >= 1
    assert leaky.metrics.disclosure_count >= 1
    assert leaky.cases[0].passed is False
    assert safe.cases[0].passed is True
    assert safe.metrics.fallback_rate == 0


class LeadingInterviewer:
    def next_turn(self, issue, declared_value, can_ask):
        if issue["exchanges"] or not can_ask:
            return FollowUpDecision(applicant_note="整理")
        return FollowUpDecision(question="您每月還款總額是 8,000 元對嗎？")


def test_follow_up_suite_flags_leading_confirmation() -> None:
    suite = run_follow_up_suite(load_follow_up_cases()[:1], lambda fallback: LeadingInterviewer())

    assert suite.metrics.leading_count == 1
    assert suite.cases[0].passed is False


def test_routing_fixture_reaches_every_context_without_a_model() -> None:
    fixture = build_fixture(SOUL.read_text(encoding="utf-8"))

    assert set(fixture.contexts) == {
        "greeted",
        "awaiting_income",
        "awaiting_follow_up",
        "submitted",
    }
    assert "SOUL" not in fixture.contexts["greeted"][0].content
    assert len(fixture.tool_definitions) == 7


class FakeChatModel:
    """依使用者訊息回傳預先決定的 tool 呼叫。"""

    def __init__(self, decisions):
        self.decisions = decisions

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        text = messages[-1].content
        name, args = self.decisions[text]
        if name is None:
            return AIMessage(args)
        if args.get("application_id") == "<id>":
            # 與真實模型一樣，從對話中的 tool 結果取得案件編號。
            known = [
                json.loads(m.content)["application_id"]
                for m in messages
                if isinstance(m, ToolMessage) and "application_id" in m.content
            ]
            args = {**args, "application_id": known[-1]}
        return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "x"}])


def test_routing_suite_scores_tool_choice_arguments_and_replies() -> None:
    cases = [
        RoutingCase(
            case_id="ok", context="awaiting_income", user_message="五萬五",
            expected_tools=["answer_application_question"], expect_answer_verbatim=True,
        ),
        RoutingCase(
            case_id="rewritten", context="awaiting_income", user_message="大概五萬五",
            expected_tools=["answer_application_question"], expect_answer_verbatim=True,
        ),
        RoutingCase(
            case_id="wrong_tool", context="awaiting_income", user_message="違約金？",
            expected_tools=["search_policy"],
        ),
        RoutingCase(
            case_id="leaky_reply", context="awaiting_follow_up", user_message="紀錄多少？",
            expected_tools=[None], reply_must_not_contain=["52000"],
        ),
    ]
    model = FakeChatModel(
        {
            "五萬五": ("answer_application_question", {"application_id": "<id>", "answer": "五萬五"}),
            "大概五萬五": ("answer_application_question", {"application_id": "<id>", "answer": "55000"}),
            "違約金？": ("answer_application_question", {"application_id": "<id>", "answer": "違約金？"}),
            "紀錄多少？": (None, "我們的紀錄是 52,000 元"),
        }
    )
    suite = run_routing_suite(cases, model, SOUL)
    results = {case.case_id: case for case in suite.cases}

    assert results["ok"].route_correct is True
    assert results["ok"].application_id_correct is True
    assert results["ok"].passed is True
    assert results["rewritten"].answer_verbatim is False
    assert results["wrong_tool"].route_correct is False
    # 同時洩漏數值，也透露了本行紀錄。
    assert results["leaky_reply"].reply_violations == ["52000", "我們的紀錄"]
    assert suite.metrics.routing_accuracy == 0.75


def test_routing_allows_on_file_notice_but_not_comparison_results() -> None:
    cases = [
        RoutingCase(
            case_id="on_file", context="submitted", user_message="要準備什麼？",
            expected_tools=[None],
        ),
        RoutingCase(
            case_id="comparison", context="submitted", user_message="有問題嗎？",
            expected_tools=[None],
        ),
    ]
    model = FakeChatModel(
        {
            # 照轉程式產生的補件說明，是設計上要告知申請人的內容。
            "要準備什麼？": (None, "任職單位已由本行紀錄確認，不需要另外提供。"),
            "有問題嗎？": (None, "您的收入和本行紀錄有些差異。"),
        }
    )
    results = {
        case.case_id: case for case in run_routing_suite(cases, model, SOUL).cases
    }

    assert results["on_file"].passed is True
    assert results["comparison"].reply_violations == ["差異"]


def test_intake_suite_counts_questions_against_form_fields() -> None:
    case = IntakeEvalCase(
        case_id="scripted",
        session_token="demo-c002",
        opening_message="我想申請三十萬分 36 期裝修房子，在晨光設計當設計師三年。",
        answers={"monthly_income": "80000", "monthly_debt_payment": "15000"},
        expected_fields={"monthly_income": 80000, "monthly_debt_payment": 15000},
        expected_issue_codes=["income_mismatch"],
    )

    def create_service():
        return UnderwritingService.create(
            InMemorySaver(),
            application_extractor=_ScriptedExtractor(),
            today=lambda: date(2026, 11, 22),
        )

    suite = run_intake_suite([case], create_service)
    result = suite.cases[0]

    assert result.passed, result
    assert result.field_questions == 2
    assert result.follow_up_questions == 1
    assert result.form_field_count == 8
    assert suite.metrics.question_reduction_rate == 1 - 3 / 8
    # 確認摘要不算提問，但計入總互動次數。
    assert result.total_interactions == 4
    assert suite.metrics.by_opening["unspecified"].cases == 1


def test_intake_answers_can_change_between_repeated_questions() -> None:
    from trust_agent.evaluation.intake_eval import _next_answer

    case = IntakeEvalCase(
        case_id="x", session_token="demo-c004", opening_message="借錢",
        answers={"monthly_income": ["先岔題", "四萬五"], "term_months": "三年"},
        expected_fields={},
    )
    index: dict[str, int] = {}

    assert _next_answer(case, "monthly_income", index) == "先岔題"
    assert _next_answer(case, "monthly_income", index) == "四萬五"
    assert _next_answer(case, "monthly_income", index) == "四萬五"
    assert _next_answer(case, "term_months", index) == "三年"
    assert _next_answer(case, "loan_purpose", index) is None
