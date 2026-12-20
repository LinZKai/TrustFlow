from datetime import datetime
from uuid import uuid4

from trust_agent.contracts import StartApplicationRequest
from trust_agent.intake import APPLICATION_FIELDS, normalize_answer
from trust_agent.state import ApplicationData, UnderwritingState


def create_application_identifiers(
    request: StartApplicationRequest,
) -> tuple[str, str]:
    """建立穩定的案件與流程識別碼；測試或外部系統可明確指定。"""

    application_id = request.application_id or (
        f"APP-{datetime.now().year}-{uuid4().hex[:8].upper()}"
    )
    thread_id = request.thread_id or str(uuid4())
    return application_id, thread_id


def create_initial_state(
    request: StartApplicationRequest,
    application_id: str,
) -> UnderwritingState:
    """將對外申請輸入轉成 LangGraph 唯一接受的初始 State。"""

    application: ApplicationData = {
        "requested_amount": None,
        "term_months": None,
        "loan_purpose": None,
        "income_source_type": None,
        "employment_tenure_months": None,
        "monthly_income": None,
        "monthly_debt_payment": None,
    }
    unknown_fields = set(request.known_application) - set(APPLICATION_FIELDS)
    if unknown_fields:
        fields = "、".join(sorted(unknown_fields))
        raise ValueError(f"不支援的申請欄位：{fields}")
    for field_name, value in request.known_application.items():
        application[field_name] = (
            normalize_answer(field_name, value)
            if value is not None
            else None
        )

    initial_message = (
        request.initial_message.strip()
        if request.initial_message is not None
        else ""
    )
    state: UnderwritingState = {
        "application_id": application_id,
        "case_stage": (
            "collecting_draft"
            if initial_message
            else "collecting_missing_fields"
        ),
        "application": application,
    }
    if request.customer_id is not None:
        state["customer_id"] = request.customer_id
    if request.bank_records:
        state["bank_records"] = [
            {**record, "facts": dict(record["facts"])}
            for record in request.bank_records
        ]
    if initial_message:
        state["conversation"] = {
            "turns": [
                {
                    "turn_id": "turn-1",
                    "role": "user",
                    "content": initial_message,
                }
            ],
            "pending_turn_id": "turn-1",
        }
    return state
