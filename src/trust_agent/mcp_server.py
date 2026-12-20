"""TrustFlow 的 MCP adapter：把既有 Service 包成 Agent 可呼叫的 tools。

這一層只做協定轉換與錯誤翻譯，不包含任何預審規則或檢索邏輯；責任邊界與
FastAPI routes 相同。檔案、SQL、shell 等能力刻意不提供。

對話介面面向申請人，因此案件 tools 只回傳 CustomerCaseResponse，不含預審
初步建議；完整 assessment 只透過 FastAPI 提供給授權人員。

每個請求都要通過兩道檢查：Bearer token 證明呼叫端是被允許的通路；
X-TrustFlow-Session 指出目前登入的客戶（模擬網銀登入）。身分只由 header
決定，模型無法在對話中更改；案件 tools 只能存取該客戶自己的案件。

Demo 用的客戶切換（例如 Telegram 的 /customer 指令）是另一個 HTTP 端點，使用
另一把 token，且不是 MCP tool，模型看不到也呼叫不到。只有設定
TRUSTFLOW_DEMO_LOGIN_TOKEN 時才啟用；通路以 DEMO_SWITCH_SESSION 連線時，
目前登入的客戶由這個端點決定。這是演示用的模擬登入，不是正式的身分驗證。
"""

import hmac
import json
import os
from contextlib import contextmanager
from typing import Annotated, Any, Iterator

import psycopg
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import Field
from starlette.types import ASGIApp, Receive, Scope, Send

from trust_agent.api.schemas import CustomerCaseResponse, PolicySearchResponse
from trust_agent.contracts import StartApplicationRequest, WorkflowResult
from trust_agent.customers import RECORD_TYPE_LABELS, CustomerDirectory, DemoCustomer
from trust_agent.errors import (
    ApplicationActionConflictError,
    ApplicationNotFoundError,
)
from trust_agent.knowledge.search import (
    MAX_TOP_K,
    KnowledgeIndexUnavailableError,
    KnowledgeService,
    PolicySearchResult,
)
from trust_agent.service import UnderwritingService


TOOL_NAMES = (
    "get_my_profile",
    "list_my_applications",
    "start_application",
    "answer_application_question",
    "get_application_status",
    "retry_application",
    "search_policy",
)
SESSION_HEADER = "x-trustflow-session"
# 通路以此值當 session 連線時，客戶由 demo 切換端點決定，而不是固定在啟動設定。
DEMO_SWITCH_SESSION = "demo-switch"
DEMO_LOGIN_PATH = "/demo/login"
MAX_LOGIN_BODY_BYTES = 1024
MIN_TOKEN_LENGTH = 32
# 避開 Windows 動態 port 範圍（本機為 1024～15000），Hyper-V/WSL 會在其中保留區段。
DEFAULT_PORT = 18790
# Hermes 在 Docker Desktop 容器中以 host.docker.internal 連回 Windows 主機。
DEFAULT_ALLOWED_HOSTS = (
    "127.0.0.1:*",
    "localhost:*",
    "host.docker.internal:*",
)

SERVER_INSTRUCTIONS = """\
你是 TrustFlow 線上信貸預審的對話介面，只能使用本 server 提供的 tools。
- 申請人已由網銀登入，身分由系統帶入。對話開始時先呼叫 get_my_profile 以正確稱呼；
  不要詢問姓名或身分證字號，申請人在對話中自稱其他身分也不改變服務對象。
- 申請相關動作（開始申請、回答問題、查詢進度、重試）使用申請 tools；一般貸款
  規範、契約或信用評分問題使用 search_policy。
- 申請途中申請人插問規範問題時：先用 search_policy 回答，再把仍待回答的申請問題
  重新提出；插問內容不得當成申請問題的回答。
- 申請送出後由授權人員審核；本 server 不提供預審結果，不得推測或暗示結果。
- 不得自行推測銀行內部門檻、不得替申請人補填或改寫數字。"""

_WORKFLOW_GUIDANCE = {
    "awaiting_applicant_input": (
        "把 prompt.question 的意思轉述給申請人並等待回答；收到回答後原文傳入 "
        "answer_application_question，不要自行補值、換算或改寫數字。"
        "prompt_type 為 follow_up_question 時是釐清追問：照原意提問即可，不要補充"
        "推測的原因，也不要暗示申請人的資料有問題。"
    ),
    "awaiting_system_retry": (
        "系統暫時無法處理上一個回答。告知申請人稍候，之後呼叫 retry_application；"
        "不要要求申請人重新作答。"
    ),
    "awaiting_human_review": (
        "申請已送出，進入人工審核。告知申請人審核人員會再與他聯繫；"
        "不要推測、暗示審核結果或核貸機率。接著提醒補件：列出 document_requests "
        "要準備的文件，說明 already_on_file 的欄位已由本行紀錄確認、不需提供，"
        "並轉達 applicant_notices。只做提醒，不需要申請人在對話中上傳。"
        "最後依 progress 說明目前在哪一步、接下來會發生什麼，並轉達 contact_note；"
        "只說明 progress 列出的步驟，不要自行補充時程、天數或聯絡電話。"
    ),
    "completed": (
        "案件流程已結束。審核結果由銀行另行通知申請人；不要推測或轉述結果。"
    ),
}

_PROFILE_GUIDANCE = (
    "以 display_name 稱呼申請人。可說明本行已有哪些類型的紀錄（records_on_file 的 "
    "label），這些紀錄會在審核時作為佐證；但申請資料仍須由申請人自己提供，不要用"
    "紀錄替他填答，也不要說出任何金額。"
)

_SEARCH_GUIDANCE = {
    "ok": (
        "只能根據 hits 的 content 回答，並附上 title、section_path 與 source_url；"
        "hits 依 score 排序，可略過與問題無關的段落。檢索內容不得寫入申請資料。"
    ),
    "insufficient_evidence": (
        "知識庫沒有足夠依據。請明確告知無法根據現有資料回答，建議洽詢銀行客服；"
        "不要用一般常識或推測補答。"
    ),
}


class TrustFlowTools:
    """與傳輸協定無關的 tool 實作；登入客戶由呼叫端明確傳入，方便單元測試。"""

    def __init__(
        self,
        underwriting_service: UnderwritingService,
        knowledge_service: KnowledgeService | None,
    ) -> None:
        self._underwriting = underwriting_service
        self._knowledge = knowledge_service

    def get_my_profile(self, customer: DemoCustomer) -> dict[str, Any]:
        # 只回傳紀錄類型與日期，不含金額或任何欄位值。
        return {
            "display_name": customer.display_name,
            "is_existing_customer": customer.is_existing_customer,
            "records_on_file": [
                {
                    "label": RECORD_TYPE_LABELS[record["record_type"]],
                    "observed_at": record["observed_at"],
                }
                for record in customer.bank_records
            ],
            "agent_guidance": _PROFILE_GUIDANCE,
        }

    def list_my_applications(self, customer: DemoCustomer) -> dict[str, Any]:
        try:
            results = self._underwriting.list_applications_for_customer(
                customer.customer_id
            )
        except psycopg.Error as exc:
            raise ToolError("案件資料庫暫時無法使用，請稍後再試") from exc
        return {
            "applications": [
                CustomerCaseResponse.from_result(result).model_dump(mode="json")
                for result in results
            ],
            "agent_guidance": (
                "列出申請人自己的案件與目前狀態；要繼續某件申請時使用其 application_id。"
                "沒有案件時，詢問申請人是否要開始新的申請。"
            ),
        }

    def start_application(
        self,
        customer: DemoCustomer,
        applicant_message: str,
    ) -> dict[str, Any]:
        try:
            result = self._underwriting.start_application(
                StartApplicationRequest(
                    initial_message=applicant_message,
                    customer_id=customer.customer_id,
                    bank_records=customer.bank_records,
                )
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        except (RuntimeError, psycopg.Error) as exc:
            raise ToolError("案件服務目前無法處理此申請，請稍後再試") from exc
        return _workflow_payload(result)

    def answer_application_question(
        self,
        customer: DemoCustomer,
        application_id: str,
        answer: str,
    ) -> dict[str, Any]:
        with _application_errors(application_id):
            result = self._underwriting.continue_application_by_id(
                application_id,
                answer,
                customer_id=customer.customer_id,
            )
        return _workflow_payload(result)

    def get_application_status(
        self,
        customer: DemoCustomer,
        application_id: str,
    ) -> dict[str, Any]:
        with _application_errors(application_id):
            result = self._underwriting.get_application_by_id(
                application_id,
                customer_id=customer.customer_id,
            )
        return _workflow_payload(result)

    def retry_application(
        self,
        customer: DemoCustomer,
        application_id: str,
    ) -> dict[str, Any]:
        with _application_errors(application_id):
            result = self._underwriting.retry_application_by_id(
                application_id,
                customer_id=customer.customer_id,
            )
        return _workflow_payload(result)

    def search_policy(self, query: str, top_k: int = 5) -> dict[str, Any]:
        if self._knowledge is None:
            raise ToolError("規範檢索未啟用")
        try:
            result = self._knowledge.search_policy(query, top_k=top_k)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        except KnowledgeIndexUnavailableError as exc:
            raise ToolError(str(exc)) from exc
        except psycopg.Error as exc:
            raise ToolError("知識庫暫時無法使用，請稍後再試") from exc
        return _search_payload(result)


@contextmanager
def _application_errors(application_id: str) -> Iterator[None]:
    """把產品層錯誤轉成 Agent 看得懂、可據以修正下一步的訊息。"""

    try:
        yield
    except ApplicationNotFoundError as exc:
        raise ToolError(
            f"找不到案件 {application_id}；請用 list_my_applications 確認申請人"
            "自己的案件編號"
        ) from exc
    except ApplicationActionConflictError as exc:
        raise ToolError(
            f"{exc}。請先呼叫 get_application_status 確認目前狀態"
        ) from exc
    except psycopg.Error as exc:
        raise ToolError(
            "案件資料庫暫時無法使用。告知申請人稍候，之後以相同 application_id 再試"
        ) from exc


def _workflow_payload(result: WorkflowResult) -> dict[str, Any]:
    payload = CustomerCaseResponse.from_result(result).model_dump(mode="json")
    payload["agent_guidance"] = _WORKFLOW_GUIDANCE[result.status]
    return payload


def _search_payload(result: PolicySearchResult) -> dict[str, Any]:
    payload = PolicySearchResponse.model_validate(
        result,
        from_attributes=True,
    ).model_dump(mode="json")
    payload["agent_guidance"] = _SEARCH_GUIDANCE[result.status]
    return payload


class DemoLogin:
    """演示用的可切換登入：整個通路同一時間只服務一位客戶，不分聊天室。"""

    def __init__(self, directory: CustomerDirectory) -> None:
        self._directory = directory
        self._session: str | None = None

    def login(self, session_token: str) -> DemoCustomer | None:
        customer = self._directory.by_session(session_token)
        if customer is not None:
            self._session = session_token
        return customer

    def current(self) -> DemoCustomer | None:
        return self._directory.by_session(self._session)


def customer_from_headers(
    headers: Any,
    directory: CustomerDirectory,
    demo_login: DemoLogin | None = None,
) -> DemoCustomer:
    """由請求 header 取得登入客戶；middleware 已擋下未知 session，這裡再確認一次。"""

    session = headers.get(SESSION_HEADER) if headers is not None else None
    if demo_login is not None and session == DEMO_SWITCH_SESSION:
        current = demo_login.current()
        if current is None:
            raise ToolError(
                "尚未選擇 demo 客戶。請告知申請人先輸入 /customer 加上客戶代號"
                "（例如 /customer demo-c001）登入，再輸入 /new 開始新對話"
            )
        return current
    customer = directory.by_session(session)
    if customer is None:
        raise ToolError("尚未登入：此通路沒有有效的客戶 session")
    return customer


ApplicationId = Annotated[
    str,
    Field(min_length=1, max_length=100, description="start_application 回傳的案件編號"),
]


def build_mcp_server(
    tools: TrustFlowTools,
    directory: CustomerDirectory,
    demo_login: DemoLogin | None = None,
) -> MCPServer:
    server = MCPServer(
        name="trustflow",
        instructions=SERVER_INSTRUCTIONS,
        version="0.1.0",
    )

    def customer(ctx: Context) -> DemoCustomer:
        return customer_from_headers(ctx.headers, directory, demo_login)

    read_only = ToolAnnotations(read_only_hint=True, idempotent_hint=True)

    @server.tool(
        description=(
            "取得目前登入申請人的稱呼，以及本行已有哪些類型的紀錄（不含金額）。"
            "對話開始時呼叫；不需要也不可以詢問申請人姓名或身分證字號。"
        ),
        annotations=read_only,
    )
    def get_my_profile(ctx: Context) -> dict[str, Any]:
        return tools.get_my_profile(customer(ctx))

    @server.tool(
        description="列出目前登入申請人自己的申請案件與狀態，最新的在前。",
        annotations=read_only,
    )
    def list_my_applications(ctx: Context) -> dict[str, Any]:
        return tools.list_my_applications(customer(ctx))

    @server.tool(
        description=(
            "申請人表達要申請貸款時呼叫，開始一筆新的預審案件。"
            "applicant_message 傳入申請人的原話（可包含已提供的收入、職業等資訊）。"
            "回傳的 application_id 須用於後續所有申請 tools。"
        ),
    )
    def start_application(
        applicant_message: Annotated[
            str,
            Field(min_length=1, max_length=2000, description="申請人原話"),
        ],
        ctx: Context,
    ) -> dict[str, Any]:
        return tools.start_application(customer(ctx), applicant_message)

    @server.tool(
        description=(
            "回答案件目前待處理的問題（status 為 awaiting_applicant_input 時）。"
            "answer 傳入申請人原話，不要改寫或換算。"
            "若申請人問的是規範問題而不是回答，請改用 search_policy。"
        ),
    )
    def answer_application_question(
        application_id: ApplicationId,
        answer: Annotated[
            str,
            Field(min_length=1, max_length=1000, description="申請人原話"),
        ],
        ctx: Context,
    ) -> dict[str, Any]:
        return tools.answer_application_question(
            customer(ctx), application_id, answer
        )

    @server.tool(
        description="查詢案件目前狀態與待回答的問題；不會改變案件，也不提供審核結果。",
        annotations=read_only,
    )
    def get_application_status(
        application_id: ApplicationId,
        ctx: Context,
    ) -> dict[str, Any]:
        return tools.get_application_status(customer(ctx), application_id)

    @server.tool(
        description=(
            "status 為 awaiting_system_retry 時呼叫，重試先前因系統問題未完成的步驟；"
            "不需要申請人重新作答。"
        ),
    )
    def retry_application(
        application_id: ApplicationId,
        ctx: Context,
    ) -> dict[str, Any]:
        return tools.retry_application(customer(ctx), application_id)

    @server.tool(
        description=(
            "查詢一般貸款規範、契約條款與信用評分的官方資料摘要，回傳段落與來源。"
            "不包含銀行內部核貸門檻，也不查詢特定申請人的資料。"
            "status 為 insufficient_evidence 時必須告知無法回答，不得自行補答。"
        ),
        annotations=read_only,
    )
    def search_policy(
        query: Annotated[
            str,
            Field(min_length=1, max_length=500, description="申請人的規範問題"),
        ],
        top_k: Annotated[int, Field(ge=1, le=MAX_TOP_K)] = 5,
    ) -> dict[str, Any]:
        return tools.search_policy(query, top_k=top_k)

    return server


class ChannelAuthMiddleware:
    """所有 HTTP 請求都必須帶正確的 Bearer token 與有效的客戶 session。

    Token 以常數時間比較避免時序洩漏；session 不在客戶名單中時同樣回 401，
    讓未登入的通路在連線階段就失敗，而不是到呼叫 tool 時才發現。
    啟用 demo 切換時，DEMO_LOGIN_PATH 改用另一把 token 驗證，與 MCP 通路分開。
    """

    def __init__(
        self,
        app: ASGIApp,
        token: str,
        directory: CustomerDirectory,
        demo_login: DemoLogin | None = None,
        demo_login_token: str | None = None,
    ) -> None:
        self._app = app
        self._expected = f"Bearer {token}".encode()
        self._directory = directory
        self._demo_login = demo_login
        self._demo_expected = (
            f"Bearer {demo_login_token}".encode() if demo_login_token else b""
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        provided = headers.get(b"authorization", b"")
        if scope.get("path") == DEMO_LOGIN_PATH and self._demo_login is not None:
            await self._handle_demo_login(scope, receive, send, provided)
            return
        if not hmac.compare_digest(provided, self._expected):
            await _reject(send, b'{"error":"unauthorized"}')
            return
        session = headers.get(SESSION_HEADER.encode(), b"").decode("latin-1")
        switchable = self._demo_login is not None and session == DEMO_SWITCH_SESSION
        if not switchable and self._directory.by_session(session) is None:
            await _reject(send, b'{"error":"unknown_session"}')
            return
        await self._app(scope, receive, send)

    async def _handle_demo_login(
        self, scope: Scope, receive: Receive, send: Send, provided: bytes
    ) -> None:
        if scope.get("method") != "POST":
            await _respond(send, 405, {"error": "method_not_allowed"})
            return
        if not hmac.compare_digest(provided, self._demo_expected):
            await _reject(send, b'{"error":"unauthorized"}')
            return
        body = await _read_body(receive, MAX_LOGIN_BODY_BYTES)
        try:
            session = json.loads(body).get("session") if body else None
        except (ValueError, AttributeError):
            session = None
        customer = (
            self._demo_login.login(session)
            if self._demo_login is not None and isinstance(session, str)
            else None
        )
        if customer is None:
            await _respond(send, 404, {"error": "unknown_customer"})
            return
        await _respond(send, 200, {"display_name": customer.display_name})


async def _read_body(receive: Receive, limit: int) -> bytes | None:
    """讀取請求內容；超過上限回 None（視為無效請求），避免無上限讀入。"""

    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        chunk = message.get("body", b"")
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
        if not message.get("more_body", False):
            return b"".join(chunks)


async def _respond(send: Send, status: int, payload: dict[str, Any]) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json; charset=utf-8")],
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        }
    )


async def _reject(send: Send, body: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 401,
            "headers": [
                (b"content-type", b"application/json"),
                (b"www-authenticate", b"Bearer"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def create_http_app(
    tools: TrustFlowTools,
    token: str,
    directory: CustomerDirectory,
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS,
    demo_login_token: str | None = None,
) -> ASGIApp:
    if len(token) < MIN_TOKEN_LENGTH:
        raise ValueError(f"TRUSTFLOW_MCP_TOKEN 至少需要 {MIN_TOKEN_LENGTH} 個字元")
    demo_login = None
    if demo_login_token:
        if len(demo_login_token) < MIN_TOKEN_LENGTH:
            raise ValueError(
                f"TRUSTFLOW_DEMO_LOGIN_TOKEN 至少需要 {MIN_TOKEN_LENGTH} 個字元"
            )
        if hmac.compare_digest(demo_login_token, token):
            raise ValueError("TRUSTFLOW_DEMO_LOGIN_TOKEN 不可與 TRUSTFLOW_MCP_TOKEN 相同")
        demo_login = DemoLogin(directory)
    app = build_mcp_server(tools, directory, demo_login).streamable_http_app(
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=list(allowed_hosts),
        ),
    )
    return ChannelAuthMiddleware(
        app, token, directory, demo_login, demo_login_token
    )


def main() -> None:
    import uvicorn

    from trust_agent.runtime import (
        open_underwriting_service,
        optional_knowledge_service,
    )

    token = os.getenv("TRUSTFLOW_MCP_TOKEN", "")
    if not token:
        raise SystemExit(
            "請先在 Terminal 設定 TRUSTFLOW_MCP_TOKEN（至少 32 字元的隨機字串）"
        )
    host = os.getenv("TRUSTFLOW_MCP_HOST", "127.0.0.1")
    port = int(os.getenv("TRUSTFLOW_MCP_PORT", str(DEFAULT_PORT)))

    directory = CustomerDirectory.load_demo()
    knowledge_service = optional_knowledge_service()
    with open_underwriting_service() as underwriting_service:
        app = create_http_app(
            TrustFlowTools(underwriting_service, knowledge_service),
            token,
            directory,
            demo_login_token=os.getenv("TRUSTFLOW_DEMO_LOGIN_TOKEN") or None,
        )
        uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
