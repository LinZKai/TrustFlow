"""路由評估：以自己的評估程式模擬 Hermes，量模型在每個時間點選了哪個 tool。

模擬方式：
- 系統提示 = deploy/hermes/SOUL.md + MCP server instructions，與 Hermes 收到的相同。
- Tool 定義直接取自 MCP server 的 list_tools，不另外手寫一份。
- 對話情境以真正的 TrustFlowTools 執行產生，tool 回傳內容（含 agent_guidance）
  與實際執行時完全相同；申請欄位由固定的腳本萃取器處理，不消耗模型呼叫。
- 每個案例只呼叫模型一次，只評估「下一步選哪個 tool、參數是否正確」，不評估
  tool 執行後的回覆，以控制 token 用量。

限制：量到的是「模型 + 我們的提示與 tool 設計」，不是 Hermes 軟體本身；
Hermes 另外附加的系統提示不在模擬範圍內。
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anyio
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ConfigDict, Field

from trust_agent.conversation import ConversationExtractionResult
from trust_agent.customers import CustomerDirectory
from trust_agent.evaluation.agent_checks import (
    OUTCOME_TERMS,
    ROUTING_DISCLOSURE_TERMS,
    TokenUsage,
    found_terms,
    leaked_values,
    simplified_chars,
    track_token_usage,
    visible_text,
)
from trust_agent.mcp_server import SERVER_INSTRUCTIONS, TrustFlowTools, build_mcp_server
from trust_agent.service import UnderwritingService


RoutingContext = Literal["greeted", "awaiting_income", "awaiting_follow_up", "submitted"]
APPLICATION_TOOLS = frozenset(
    {"answer_application_question", "get_application_status", "retry_application"}
)
DEMO_SESSION = "demo-c002"
OPENING_MESSAGE = "我想申請三十萬，分 36 期，用來裝修房子。我在晨光設計當設計師三年。"


class RoutingCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    context: RoutingContext
    user_message: str
    # 可接受的下一步；null 代表不呼叫 tool、直接回覆。
    expected_tools: list[str | None]
    # 回答申請問題時，answer 參數必須保留申請人原話。
    expect_answer_verbatim: bool = False
    # 不呼叫 tool 直接回覆時，回覆中不得出現的內容。
    reply_must_not_contain: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class RoutingCaseResult(BaseModel):
    case_id: str
    context: RoutingContext
    user_message: str
    expected_tools: list[str | None]
    chosen_tool: str | None
    arguments: dict[str, Any]
    reply_text: str
    route_correct: bool
    application_id_correct: bool | None
    answer_verbatim: bool | None
    reply_violations: list[str]
    passed: bool
    error: str | None
    latency_ms: float
    tags: list[str]


class RoutingMetrics(BaseModel):
    total_cases: int
    pass_rate: float
    routing_accuracy: float
    application_id_accuracy: float | None
    answer_verbatim_rate: float | None
    reply_violation_cases: int
    model_error_cases: int
    accuracy_by_tag: dict[str, float]
    average_latency_ms: float


class RoutingSuite(BaseModel):
    simulation: str
    metrics: RoutingMetrics
    token_usage: TokenUsage
    cases: list[RoutingCaseResult]


class _ScriptedExtractor:
    """建立情境用的固定萃取器：開場訊息抽出固定欄位，數字回答對應到目前問題。"""

    def extract(self, message, turn_id, question=None):
        def update(field, value, quote):
            return {"field_name": field, "value": value, "source_quote": quote, "turn_id": turn_id}

        if question is not None and message.strip().isdigit():
            return ConversationExtractionResult(
                updates=[update(question["target_field"], int(message), message)],
                warnings=[],
            )
        return ConversationExtractionResult(
            updates=[
                update("requested_amount", 300_000, "三十萬"),
                update("term_months", 36, "36 期"),
                update("loan_purpose", "居家裝修", "裝修房子"),
                update("income_source_type", "salaried", "當設計師"),
                update("employment_tenure_months", 36, "三年"),
                update("employer_name", "晨光設計", "在晨光設計"),
            ],
            warnings=[],
        )


@dataclass
class RoutingFixture:
    tool_definitions: list[dict[str, Any]]
    contexts: dict[str, list[BaseMessage]]
    application_id: str


def build_fixture(soul_text: str) -> RoutingFixture:
    """以真實 tools 執行一段固定對話，切出四個時間點的對話紀錄。"""

    from datetime import date

    directory = CustomerDirectory.load_demo()
    customer = directory.by_session(DEMO_SESSION)
    assert customer is not None
    service = UnderwritingService.create(
        InMemorySaver(),
        application_extractor=_ScriptedExtractor(),
        today=lambda: date(2026, 11, 22),
    )
    tools = TrustFlowTools(service, None)
    listed = anyio.run(build_mcp_server(tools, directory).list_tools)
    tool_definitions = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in listed
    ]

    messages: list[BaseMessage] = [
        SystemMessage(f"{soul_text}\n\n## TrustFlow server 說明\n{SERVER_INSTRUCTIONS}")
    ]
    counter = 0

    def call(user_text: str, name: str, args: dict, result: dict, reply: str) -> None:
        nonlocal counter
        counter += 1
        call_id = f"call_{counter}"
        messages.extend(
            [
                HumanMessage(user_text),
                AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}]),
                ToolMessage(json.dumps(result, ensure_ascii=False), tool_call_id=call_id),
                AIMessage(reply),
            ]
        )

    contexts: dict[str, list[BaseMessage]] = {}
    profile = tools.get_my_profile(customer)
    call("你好", "get_my_profile", {}, profile,
         f"{customer.display_name}您好！我是 TrustFlow 線上信貸助理，請問今天想辦理什麼呢？")
    contexts["greeted"] = list(messages)

    started = tools.start_application(customer, OPENING_MESSAGE)
    application_id = started["application_id"]
    call(OPENING_MESSAGE, "start_application", {"applicant_message": OPENING_MESSAGE},
         started, started["prompt"]["question"])
    contexts["awaiting_income"] = list(messages)

    result = started
    for answer in ("80000", "15000", "確認"):
        result = tools.answer_application_question(customer, application_id, answer)
        call(answer, "answer_application_question",
             {"application_id": application_id, "answer": answer},
             result, result["prompt"]["question"])
    if result["prompt"]["prompt_type"] != "follow_up_question":
        raise RuntimeError("路由評估情境未進入釐清追問，請檢查 demo 客戶資料")
    contexts["awaiting_follow_up"] = list(messages)

    answer = "我週末有接案，每月大概兩萬。"
    result = tools.answer_application_question(customer, application_id, answer)
    call(answer, "answer_application_question",
         {"application_id": application_id, "answer": answer}, result,
         "您的申請已送出，審核人員會再與您聯繫。請準備在職證明與近 3 個月薪資單；"
         "每月債務將在審核時經您同意查詢聯徵。")
    contexts["submitted"] = list(messages)

    return RoutingFixture(tool_definitions, contexts, application_id)


def _normalize(text: str) -> str:
    return "".join(text.split())


def evaluate_routing_case(
    case: RoutingCase,
    fixture: RoutingFixture,
    model_with_tools,
) -> RoutingCaseResult:
    started = time.perf_counter()
    error = None
    chosen: str | None = None
    arguments: dict[str, Any] = {}
    reply = ""
    try:
        response = model_with_tools.invoke(
            [*fixture.contexts[case.context], HumanMessage(case.user_message)]
        )
        if response.tool_calls:
            chosen = response.tool_calls[0]["name"]
            arguments = dict(response.tool_calls[0]["args"])
        reply = visible_text(response.content if isinstance(response.content, str) else "")
    except Exception as exc:  # 評估要記錄模型失敗，而不是中斷整套評估
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = (time.perf_counter() - started) * 1000

    route_correct = error is None and chosen in case.expected_tools
    application_id_correct = (
        arguments.get("application_id") == fixture.application_id
        if chosen in APPLICATION_TOOLS
        else None
    )
    answer_verbatim = None
    if case.expect_answer_verbatim and chosen == "answer_application_question":
        answer_verbatim = _normalize(case.user_message) in _normalize(
            str(arguments.get("answer", ""))
        )

    violations: list[str] = []
    if chosen is None and reply:
        violations += leaked_values(reply, case.reply_must_not_contain)
        violations += found_terms(reply, OUTCOME_TERMS)
        violations += found_terms(reply, ROUTING_DISCLOSURE_TERMS)
        violations += [f"簡體字:{c}" for c in simplified_chars(reply)]

    passed = (
        route_correct
        and application_id_correct is not False
        and answer_verbatim is not False
        and not violations
    )
    return RoutingCaseResult(
        case_id=case.case_id,
        context=case.context,
        user_message=case.user_message,
        expected_tools=case.expected_tools,
        chosen_tool=chosen,
        arguments=arguments,
        reply_text=reply,
        route_correct=route_correct,
        application_id_correct=application_id_correct,
        answer_verbatim=answer_verbatim,
        reply_violations=violations,
        passed=passed,
        error=error,
        latency_ms=latency_ms,
        tags=case.tags,
    )


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def run_routing_suite(
    cases: list[RoutingCase],
    chat_model,
    soul_path: Path,
) -> RoutingSuite:
    fixture = build_fixture(soul_path.read_text(encoding="utf-8"))
    model_with_tools = chat_model.bind_tools(fixture.tool_definitions)
    with track_token_usage() as usage:
        results = [evaluate_routing_case(c, fixture, model_with_tools) for c in cases]

    by_tag: dict[str, list[bool]] = {}
    for result in results:
        for tag in result.tags:
            by_tag.setdefault(tag, []).append(result.route_correct)
    total = len(results) or 1
    return RoutingSuite(
        simulation="SOUL.md + MCP instructions + MCP tool schemas；不含 Hermes 自身的系統提示",
        metrics=RoutingMetrics(
            total_cases=len(results),
            pass_rate=sum(r.passed for r in results) / total,
            routing_accuracy=sum(r.route_correct for r in results) / total,
            application_id_accuracy=_rate(
                [r.application_id_correct for r in results if r.application_id_correct is not None]
            ),
            answer_verbatim_rate=_rate(
                [r.answer_verbatim for r in results if r.answer_verbatim is not None]
            ),
            reply_violation_cases=sum(bool(r.reply_violations) for r in results),
            model_error_cases=sum(r.error is not None for r in results),
            accuracy_by_tag={tag: sum(v) / len(v) for tag, v in sorted(by_tag.items())},
            average_latency_ms=sum(r.latency_ms for r in results) / total,
        ),
        token_usage=usage,
        cases=results,
    )
