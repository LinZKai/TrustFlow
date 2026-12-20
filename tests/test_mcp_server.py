import json
from datetime import date
from unittest.mock import Mock

import anyio
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from mcp.server.mcpserver.exceptions import ToolError
from starlette.testclient import TestClient

from test_knowledge_search import FakeProvider, FakeSearchRepository, make_hit
from trust_agent.conversation import ConversationExtractionResult
from trust_agent.customers import CustomerDirectory
from trust_agent.knowledge.search import KnowledgeService
from trust_agent.mcp_server import (
    DEMO_LOGIN_PATH,
    DEMO_SWITCH_SESSION,
    SESSION_HEADER,
    TOOL_NAMES,
    TrustFlowTools,
    build_mcp_server,
    create_http_app,
)
from trust_agent.service import UnderwritingService


TOKEN = "t" * 40
MESSAGE = "我想申請二十萬分二十四期拿來進修，固定受僱一年半，在信任科技上班"
DIRECTORY = CustomerDirectory.load_demo()
PAYROLL_CUSTOMER = DIRECTORY.by_session("demo-c001")
NEW_CUSTOMER = DIRECTORY.by_session("demo-c004")
MCP_HEADERS = {
    "accept": "application/json, text/event-stream",
    "authorization": f"Bearer {TOKEN}",
    SESSION_HEADER: "demo-c001",
}


def partial_extractor() -> Mock:
    """只抽出部分欄位，讓案件停在追問月收入。"""

    def extract(message, turn_id, question=None):
        if question is not None and message.isdigit():
            # 追問數字欄位時，把回答直接對應到該欄位。
            return ConversationExtractionResult(
                updates=[
                    {
                        "field_name": question["target_field"],
                        "value": int(message),
                        "source_quote": message,
                        "turn_id": turn_id,
                    }
                ],
                warnings=[],
            )
        updates = [
            ("requested_amount", 200_000, "申請二十萬"),
            ("term_months", 24, "分二十四期"),
            ("loan_purpose", "進修", "拿來進修"),
            ("income_source_type", "salaried", "固定受僱"),
            ("employment_tenure_months", 18, "一年半"),
            ("employer_name", "信任科技", "在信任科技上班"),
        ]
        return ConversationExtractionResult(
            updates=[
                {
                    "field_name": field,
                    "value": value,
                    "source_quote": quote,
                    "turn_id": turn_id,
                }
                for field, value, quote in updates
            ],
            warnings=[],
        )

    extractor = Mock()
    extractor.extract.side_effect = extract
    return extractor


def make_service() -> UnderwritingService:
    return UnderwritingService.create(
        InMemorySaver(),
        application_extractor=partial_extractor(),
        # demo 紀錄日期固定，避免日後執行時被判為過期。
        today=lambda: date(2026, 11, 22),
    )


def make_tools(knowledge: KnowledgeService | None = None) -> TrustFlowTools:
    return TrustFlowTools(make_service(), knowledge)


def test_demo_directory_resolves_sessions_to_customers() -> None:
    assert PAYROLL_CUSTOMER.customer_id == "C001"
    assert PAYROLL_CUSTOMER.bank_records[0]["record_type"] == "payroll_deposit"
    assert NEW_CUSTOMER.bank_records == ()
    assert DIRECTORY.by_session("demo-unknown") is None
    assert DIRECTORY.by_session(None) is None


def test_directory_rejects_unknown_record_fields() -> None:
    payload = {
        "customers": [
            {
                "customer_id": "X1",
                "session_token": "demo-x1",
                "display_name": "測試",
                "is_existing_customer": True,
                "bank_records": [
                    {
                        "record_id": "R1",
                        "record_type": "payroll_deposit",
                        "observed_at": "2026-10-31",
                        "facts": {"credit_score": 700},
                    }
                ],
            }
        ]
    }

    with pytest.raises(ValueError, match="credit_score"):
        CustomerDirectory.from_payload(payload)


def test_server_exposes_only_the_business_tools() -> None:
    server = build_mcp_server(make_tools(), DIRECTORY)

    tools = anyio.run(server.list_tools)
    prompts = anyio.run(server.list_prompts)
    resources = anyio.run(server.list_resources)

    assert tuple(tool.name for tool in tools) == TOOL_NAMES
    # 登入身分由 header 注入，不能出現在 tool 參數中讓模型填寫。
    for tool in tools:
        assert "ctx" not in tool.input_schema.get("properties", {})
        assert "customer_id" not in tool.input_schema.get("properties", {})
    assert prompts == []
    assert resources == []


def test_profile_lists_record_types_without_amounts() -> None:
    profile = make_tools().get_my_profile(PAYROLL_CUSTOMER)

    assert profile["display_name"] == "王先生"
    assert profile["records_on_file"] == [
        {"label": "本行薪資轉帳紀錄", "observed_at": "2026-10-31"}
    ]
    assert "76000" not in json.dumps(profile)
    assert "信任科技" not in json.dumps(profile, ensure_ascii=False)


def test_application_tools_drive_the_workflow_with_guidance() -> None:
    service = make_service()
    tools = TrustFlowTools(service, None)

    started = tools.start_application(PAYROLL_CUSTOMER, MESSAGE)

    assert started["status"] == "awaiting_applicant_input"
    assert "thread_id" not in started
    assert "answer_application_question" in started["agent_guidance"]

    application_id = started["application_id"]
    status = tools.get_application_status(PAYROLL_CUSTOMER, application_id)
    assert status["prompt"] == started["prompt"]

    # 登入客戶與其銀行紀錄跟著案件保存，經過 Graph 執行後仍在。
    result = service.get_application_by_id(application_id)
    snapshot = service.get_workflow_snapshot(result.thread_id)
    assert result.customer_id == "C001"
    assert snapshot.values["bank_records"][0]["record_id"] == "PAY-C001-2610"


def test_customers_only_see_their_own_applications() -> None:
    tools = make_tools()
    application_id = tools.start_application(PAYROLL_CUSTOMER, MESSAGE)[
        "application_id"
    ]

    with pytest.raises(ToolError, match="找不到案件"):
        tools.get_application_status(NEW_CUSTOMER, application_id)
    with pytest.raises(ToolError, match="找不到案件"):
        tools.answer_application_question(NEW_CUSTOMER, application_id, "55000")

    own = tools.list_my_applications(PAYROLL_CUSTOMER)["applications"]
    other = tools.list_my_applications(NEW_CUSTOMER)["applications"]
    assert [case["application_id"] for case in own] == [application_id]
    assert other == []


def test_submitted_application_hides_assessment_from_applicant() -> None:
    tools = make_tools()
    case = tools.start_application(PAYROLL_CUSTOMER, MESSAGE)
    answers = {
        "monthly_income": "55000",
        "monthly_debt_payment": "10000",
        None: "確認",
    }

    for _ in range(5):
        if case["status"] != "awaiting_applicant_input":
            break
        case = tools.answer_application_question(
            PAYROLL_CUSTOMER,
            case["application_id"],
            answers[case["prompt"]["target_field"]],
        )

    assert case["status"] == "awaiting_human_review"
    assert set(case) == {
        "application_id",
        "status",
        "application",
        "prompt",
        "document_requests",
        "already_on_file",
        "applicant_notices",
        "progress",
        "contact_note",
        "agent_guidance",
    }
    serialized = str(case)
    for leaked in ("preliminary_pass", "recommendation", "rule_findings"):
        assert leaked not in serialized
    assert "不要推測" in case["agent_guidance"]
    # 送出後停在「審核人員聯繫與補件」，並告訴申請人如何查詢與聯繫。
    current = [step["code"] for step in case["progress"] if step["state"] == "current"]
    assert current == ["reviewer_contact"]
    assert case["application_id"] in case["contact_note"]
    assert "progress" in case["agent_guidance"]


def test_progress_starts_at_online_application_before_submission() -> None:
    started = make_tools().start_application(PAYROLL_CUSTOMER, MESSAGE)

    states = {step["code"]: step["state"] for step in started["progress"]}
    assert states["online_application"] == "current"
    assert states["disbursement"] == "upcoming"
    assert started["contact_note"] is None


def test_application_errors_tell_the_agent_how_to_recover() -> None:
    tools = make_tools()

    with pytest.raises(ToolError, match="找不到案件"):
        tools.get_application_status(PAYROLL_CUSTOMER, "APP-UNKNOWN")

    application_id = tools.start_application(PAYROLL_CUSTOMER, MESSAGE)[
        "application_id"
    ]
    with pytest.raises(ToolError, match="get_application_status"):
        tools.retry_application(PAYROLL_CUSTOMER, application_id)


def test_search_policy_requires_enabled_knowledge_service() -> None:
    with pytest.raises(ToolError, match="規範檢索未啟用"):
        make_tools().search_policy("提前清償")


def test_search_policy_returns_citations_or_refusal_guidance() -> None:
    answered = make_tools(
        KnowledgeService(
            FakeProvider(),
            FakeSearchRepository([make_hit("chunk-a", 0.82)]),
            min_score=0.5,
        )
    ).search_policy("提前還款要付違約金嗎？")
    refused = make_tools(
        KnowledgeService(
            FakeProvider(),
            FakeSearchRepository([make_hit("chunk-a", 0.31)]),
            min_score=0.5,
        )
    ).search_policy("房貸寬限期最長幾年？")

    assert answered["hits"][0]["source_url"].startswith("https://")
    assert "source_url" in answered["agent_guidance"]
    assert refused["status"] == "insufficient_evidence"
    assert refused["hits"] == []
    assert "不要用一般常識" in refused["agent_guidance"]


INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}


def test_http_app_rejects_missing_token_or_unknown_session() -> None:
    app = create_http_app(make_tools(), TOKEN, DIRECTORY)

    def post(**overrides: str):
        headers = {**MCP_HEADERS, **overrides}
        return client.post(
            "/mcp",
            json=INITIALIZE,
            headers={k: v for k, v in headers.items() if v},
        )

    with TestClient(app, base_url="http://127.0.0.1:18790") as client:
        missing_token = post(authorization="")
        wrong_token = post(authorization="Bearer wrong")
        missing_session = post(**{SESSION_HEADER: ""})
        unknown_session = post(**{SESSION_HEADER: "demo-unknown"})
        accepted = post()

    assert missing_token.status_code == 401
    assert wrong_token.status_code == 401
    assert missing_session.status_code == 401
    assert unknown_session.json() == {"error": "unknown_session"}
    assert accepted.status_code == 200


def test_http_tool_call_uses_session_header_as_identity() -> None:
    app = create_http_app(make_tools(), TOKEN, DIRECTORY)

    with TestClient(app, base_url="http://127.0.0.1:18790") as client:
        initialized = client.post("/mcp", json=INITIALIZE, headers=MCP_HEADERS)
        headers = {
            **MCP_HEADERS,
            "mcp-session-id": initialized.headers["mcp-session-id"],
            "mcp-protocol-version": "2025-06-18",
        }
        client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=headers,
        )
        response = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "get_my_profile", "arguments": {}},
            },
            headers=headers,
        )

    assert response.status_code == 200
    assert "王先生" in response.content.decode("utf-8")


def test_http_app_rejects_unexpected_host_header() -> None:
    app = create_http_app(make_tools(), TOKEN, DIRECTORY)

    with TestClient(app, base_url="http://evil.example") as client:
        response = client.post("/mcp", json={}, headers=MCP_HEADERS)

    assert response.status_code in {400, 421}


def test_http_app_requires_long_random_token() -> None:
    with pytest.raises(ValueError, match="32"):
        create_http_app(make_tools(), "short-token", DIRECTORY)


DEMO_LOGIN_TOKEN = "d" * 40
SWITCH_HEADERS = {**MCP_HEADERS, SESSION_HEADER: DEMO_SWITCH_SESSION}


def call_profile(client: TestClient, headers: dict[str, str]):
    initialized = client.post("/mcp", json=INITIALIZE, headers=headers)
    session_headers = {
        **headers,
        "mcp-session-id": initialized.headers["mcp-session-id"],
        "mcp-protocol-version": "2025-06-18",
    }
    client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers=session_headers,
    )
    return client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "get_my_profile", "arguments": {}},
        },
        headers=session_headers,
    ).content.decode("utf-8")


def demo_login(client: TestClient, session: str, token: str = DEMO_LOGIN_TOKEN):
    return client.post(
        DEMO_LOGIN_PATH,
        json={"session": session},
        headers={"authorization": f"Bearer {token}"},
    )


def test_demo_switch_session_follows_the_login_endpoint() -> None:
    app = create_http_app(
        make_tools(), TOKEN, DIRECTORY, demo_login_token=DEMO_LOGIN_TOKEN
    )

    with TestClient(app, base_url="http://127.0.0.1:18790") as client:
        before_login = call_profile(client, SWITCH_HEADERS)
        first = demo_login(client, "demo-c001")
        as_first = call_profile(client, SWITCH_HEADERS)
        demo_login(client, "demo-c002")
        as_second = call_profile(client, SWITCH_HEADERS)

    assert "/customer" in before_login
    assert first.json() == {"display_name": "王先生"}
    assert "王先生" in as_first
    assert "陳小姐" in as_second


def test_demo_login_uses_its_own_token_and_known_customers() -> None:
    app = create_http_app(
        make_tools(), TOKEN, DIRECTORY, demo_login_token=DEMO_LOGIN_TOKEN
    )

    with TestClient(app, base_url="http://127.0.0.1:18790") as client:
        with_channel_token = demo_login(client, "demo-c001", token=TOKEN)
        unknown = demo_login(client, "demo-unknown")
        wrong_method = client.get(
            DEMO_LOGIN_PATH,
            headers={"authorization": f"Bearer {DEMO_LOGIN_TOKEN}"},
        )
        oversized = client.post(
            DEMO_LOGIN_PATH,
            content=b"x" * 5000,
            headers={"authorization": f"Bearer {DEMO_LOGIN_TOKEN}"},
        )

    assert with_channel_token.status_code == 401
    assert unknown.status_code == 404
    assert wrong_method.status_code == 405
    assert oversized.status_code == 404


def test_demo_switching_is_off_unless_configured() -> None:
    app = create_http_app(make_tools(), TOKEN, DIRECTORY)

    with TestClient(app, base_url="http://127.0.0.1:18790") as client:
        login = demo_login(client, "demo-c001")
        switch_session = client.post("/mcp", json=INITIALIZE, headers=SWITCH_HEADERS)

    # 沒有啟用時，切換端點不存在（被當成一般 MCP 請求，token 不符），也不接受切換用 session。
    assert login.status_code == 401
    assert switch_session.json() == {"error": "unknown_session"}


def test_demo_login_token_must_differ_from_channel_token() -> None:
    with pytest.raises(ValueError, match="不可與"):
        create_http_app(make_tools(), TOKEN, DIRECTORY, demo_login_token=TOKEN)
    with pytest.raises(ValueError, match="32"):
        create_http_app(make_tools(), TOKEN, DIRECTORY, demo_login_token="short")
