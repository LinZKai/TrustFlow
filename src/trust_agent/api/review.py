"""審核人員後台：依分流排序的案件佇列與整理好的案件檢視。

屬於內部通路，與客戶對話介面分開：這裡看得到初步建議、紀錄數值與追問紀錄。
標籤與格式都在 Python 端產生，頁面只負責呈現。POC 未做行員登入，
只應在本機（uvicorn 預設 127.0.0.1）執行。
"""

from functools import lru_cache
from importlib import resources

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from trust_agent.api.routes import get_underwriting_service
from trust_agent.contracts import WorkflowResult
from trust_agent.customers import CustomerDirectory
from trust_agent.errors import ApplicationNotFoundError
from trust_agent.evidence import APPLICATION_TERM_FIELDS, DATA_READINESS_LABELS
from trust_agent.intake import APPLICATION_FIELDS, FIELD_LABELS, INCOME_SOURCE_LABELS
from trust_agent.reporting import ISSUE_LABELS
from trust_agent.service import UnderwritingService


router = APIRouter(tags=["review"])

STATUS_LABELS = {
    "awaiting_applicant_input": "申請中",
    "awaiting_system_retry": "系統重試中",
    "awaiting_human_review": "待審核",
    "completed": "已結案",
}
RECOMMENDATION_LABELS = {
    "preliminary_pass": "初步符合規則",
    "needs_review": "需人工判斷",
    "preliminary_decline": "初步不符規則",
}
PRIORITY_LABELS = {
    "attention": "優先處理",
    "standard": "一般",
    "fast_track": "快速通道",
}
_PRIORITY_ORDER = {"attention": 0, "standard": 1, "fast_track": 2}
_EVIDENCE_LABELS = {
    ("bank_record", "verified"): "本行紀錄確認",
    ("document_verified", "verified"): "文件確認",
    ("external_credit", "verified"): "聯徵確認",
    "conflicting": "與本行紀錄不一致",
    "stale": "本行紀錄已過期",
    "pending_verification": "待聯徵確認",
    "unverified": "客戶自述，待補件",
}


class ReviewQueueItem(BaseModel):
    application_id: str
    customer_name: str | None
    status: str
    status_label: str
    review_priority: str | None
    priority_label: str | None
    recommendation_label: str | None
    requested_amount: str
    loan_purpose: str
    issue_count: int


class ReviewFieldRow(BaseModel):
    label: str
    value: str
    evidence_label: str
    evidence_status: str


class ReviewExchange(BaseModel):
    question: str
    answer: str


class ReviewIssue(BaseModel):
    label: str
    detail: str
    handled_in_chat: bool
    exchanges: list[ReviewExchange]
    applicant_note: str | None


class ReviewDocument(BaseModel):
    document: str
    fields: str
    reason: str


class ReviewCase(BaseModel):
    application_id: str
    customer_name: str | None
    customer_id: str | None
    status_label: str
    review_priority: str | None
    priority_label: str | None
    priority_reasons: list[str]
    recommendation_label: str | None
    data_readiness_label: str | None
    fields: list[ReviewFieldRow]
    issues: list[ReviewIssue]
    documents: list[ReviewDocument]
    applicant_notices: list[str]
    rule_findings: list[str]
    report_text: str | None


@lru_cache(maxsize=1)
def _directory() -> CustomerDirectory:
    return CustomerDirectory.load_demo()


def _customer_name(customer_id: str | None) -> str | None:
    if customer_id is None:
        return "內部建立（非客戶通路）"
    customer = _directory().by_customer_id(customer_id)
    return customer.display_name if customer else customer_id


def _format_value(field_name: str, value) -> str:
    if value is None or value == "":
        return "—"
    if field_name == "income_source_type":
        return INCOME_SOURCE_LABELS.get(value, str(value))
    if field_name in {"requested_amount", "monthly_income", "monthly_debt_payment"}:
        return f"{value:,} 元"
    if field_name in {"term_months", "employment_tenure_months", "business_operating_months"}:
        return f"{value} 個月"
    return str(value)


def _evidence_label(field_name: str, evidence) -> tuple[str, str]:
    if field_name in APPLICATION_TERM_FIELDS:
        return "申請條件", "term"
    if field_name == "monthly_debt_payment" and (
        not evidence or evidence["verification_status"] == "unverified"
    ):
        # 債務不請申請人補件，審核時經同意查詢聯徵。
        return _EVIDENCE_LABELS["pending_verification"], "pending_verification"
    if not evidence:
        return _EVIDENCE_LABELS["unverified"], "unverified"
    key = (evidence["source"], evidence["verification_status"])
    status_ = evidence["verification_status"]
    return _EVIDENCE_LABELS.get(key) or _EVIDENCE_LABELS.get(status_, status_), status_


def _queue_item(result: WorkflowResult) -> ReviewQueueItem:
    assessment = result.assessment or {}
    priority = assessment.get("review_priority")
    recommendation = assessment.get("recommendation")
    return ReviewQueueItem(
        application_id=result.application_id,
        customer_name=_customer_name(result.customer_id),
        status=result.status,
        status_label=STATUS_LABELS[result.status],
        review_priority=priority,
        priority_label=PRIORITY_LABELS.get(priority) if priority else None,
        recommendation_label=RECOMMENDATION_LABELS.get(recommendation)
        if recommendation
        else None,
        requested_amount=_format_value(
            "requested_amount", result.application.get("requested_amount")
        ),
        loan_purpose=_format_value("loan_purpose", result.application.get("loan_purpose")),
        issue_count=len(assessment.get("verification_issues", [])),
    )


def build_review_case(result: WorkflowResult) -> ReviewCase:
    assessment = result.assessment or {}
    priority = assessment.get("review_priority")
    recommendation = assessment.get("recommendation")
    readiness = assessment.get("data_readiness")

    fields = []
    for field_name in APPLICATION_FIELDS:
        value = result.application.get(field_name)
        if value is None or value == "":
            continue
        label, status_ = _evidence_label(field_name, result.field_evidence.get(field_name))
        fields.append(
            ReviewFieldRow(
                label=FIELD_LABELS[field_name],
                value=_format_value(field_name, value),
                evidence_label=label,
                evidence_status=status_,
            )
        )

    return ReviewCase(
        application_id=result.application_id,
        customer_name=_customer_name(result.customer_id),
        customer_id=result.customer_id,
        status_label=STATUS_LABELS[result.status],
        review_priority=priority,
        priority_label=PRIORITY_LABELS.get(priority) if priority else None,
        priority_reasons=assessment.get("priority_reasons", []),
        recommendation_label=RECOMMENDATION_LABELS.get(recommendation)
        if recommendation
        else None,
        data_readiness_label=DATA_READINESS_LABELS.get(readiness) if readiness else None,
        fields=fields,
        issues=[
            ReviewIssue(
                label=ISSUE_LABELS[issue["code"]],
                detail=issue["reviewer_detail"],
                handled_in_chat=issue["resolution"] == "follow_up",
                exchanges=[
                    ReviewExchange(question=e["question"], answer=e["answer"])
                    for e in issue["exchanges"]
                ],
                applicant_note=issue["applicant_note"],
            )
            for issue in assessment.get("verification_issues", [])
        ],
        documents=[
            ReviewDocument(
                document=item["document"],
                fields="、".join(FIELD_LABELS[name] for name in item["fields"]),
                reason=item["reason"],
            )
            for item in assessment.get("document_requests", [])
        ],
        applicant_notices=assessment.get("applicant_notices", []),
        rule_findings=assessment.get("rule_findings", []),
        report_text=assessment.get("report_text"),
    )


@router.get("/v1/review/applications", response_model=list[ReviewQueueItem])
def list_review_queue(
    service: UnderwritingService = Depends(get_underwriting_service),
) -> list[ReviewQueueItem]:
    """待審核案件依分流排序（優先處理在前），申請中的案件排在最後。"""

    items = [_queue_item(result) for result in service.list_applications()]
    # sorted 為穩定排序：同一分流內維持由新到舊。
    return sorted(items, key=lambda item: _PRIORITY_ORDER.get(item.review_priority, 3))


@router.get("/v1/review/applications/{application_id}", response_model=ReviewCase)
def get_review_case(
    application_id: str,
    service: UnderwritingService = Depends(get_underwriting_service),
) -> ReviewCase:
    try:
        result = service.get_application_by_id(application_id)
    except ApplicationNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return build_review_case(result)


@router.get("/review", response_class=HTMLResponse, include_in_schema=False)
def review_page() -> HTMLResponse:
    html = resources.files("trust_agent.api").joinpath("static/review.html")
    return HTMLResponse(html.read_text(encoding="utf-8"))
