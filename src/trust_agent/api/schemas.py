from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from trust_agent.contracts import PromptType, WorkflowResult, WorkflowStatus
from trust_agent.knowledge.search import MAX_TOP_K, SearchStatus
from trust_agent.progress import StepState, application_progress, contact_note
from trust_agent.state import (
    ApplicationField,
    CaseStage,
    DataReadiness,
    IncomeSourceType,
    Recommendation,
    ReviewPriority,
)


NonEmptyText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


class KnownApplicationInput(BaseModel):
    """可由既有系統或表單一併帶入的結構化申請資料。"""

    model_config = ConfigDict(extra="forbid")

    requested_amount: int | None = Field(default=None, gt=0)
    term_months: int | None = Field(default=None, gt=0)
    loan_purpose: NonEmptyText | None = None
    income_source_type: IncomeSourceType | None = None
    employment_tenure_months: int | None = Field(default=None, ge=0)
    monthly_income: int | None = Field(default=None, ge=0)
    monthly_debt_payment: int | None = Field(default=None, ge=0)
    employer_name: NonEmptyText | None = None
    business_scope: NonEmptyText | None = None
    business_operating_months: int | None = Field(default=None, ge=0)
    income_source_description: NonEmptyText | None = None


class StartApplicationBody(BaseModel):
    """建立申請案件的 HTTP request body。"""

    model_config = ConfigDict(extra="forbid")

    initial_message: NonEmptyText | None = None
    known_application: KnownApplicationInput = Field(
        default_factory=KnownApplicationInput
    )


class ApplicationMessageBody(BaseModel):
    """申請人對目前問題的單一回答。"""

    model_config = ConfigDict(extra="forbid")

    message: NonEmptyText


class ApplicationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requested_amount: int | None
    term_months: int | None
    loan_purpose: str | None
    income_source_type: IncomeSourceType | None
    employment_tenure_months: int | None
    monthly_income: int | None
    monthly_debt_payment: int | None
    employer_name: str | None = None
    business_scope: str | None = None
    business_operating_months: int | None = None
    income_source_description: str | None = None


class WorkflowPromptResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    prompt_type: PromptType
    question: str
    target_field: ApplicationField | None = None
    question_code: str | None = None
    error: str | None = None


class DocumentRequestResponse(BaseModel):
    document: str
    fields: list[ApplicationField]
    reason: str


class OnFileItemResponse(BaseModel):
    field_name: ApplicationField
    source_label: str


class ProgressStepResponse(BaseModel):
    code: str
    title: str
    description: str
    state: StepState


class FollowUpExchangeResponse(BaseModel):
    question: str
    answer: str
    answer_turn_id: str


class VerificationIssueResponse(BaseModel):
    code: str
    field_name: ApplicationField
    record_id: str
    reviewer_detail: str
    resolution: str
    status: str
    exchanges: list[FollowUpExchangeResponse]
    applicant_note: str | None


class AssessmentResponse(BaseModel):
    data_readiness: DataReadiness
    fields_requiring_verification: list[ApplicationField]
    rule_findings: list[str]
    recommendation: Recommendation
    document_requests: list[DocumentRequestResponse] = Field(default_factory=list)
    already_on_file: list[OnFileItemResponse] = Field(default_factory=list)
    applicant_notices: list[str] = Field(default_factory=list)
    verification_issues: list[VerificationIssueResponse] = Field(
        default_factory=list
    )
    review_priority: ReviewPriority | None = None
    priority_reasons: list[str] = Field(default_factory=list)
    report_text: str | None = None


class WorkflowResponse(BaseModel):
    """HTTP 對外結果；刻意不回傳 LangGraph thread_id。"""

    model_config = ConfigDict(from_attributes=True)

    application_id: str
    status: WorkflowStatus
    case_stage: CaseStage
    application: ApplicationResponse
    prompt: WorkflowPromptResponse | None = None
    assessment: AssessmentResponse | None = None

    @classmethod
    def from_result(cls, result: WorkflowResult) -> "WorkflowResponse":
        return cls.model_validate(result, from_attributes=True)


class CustomerCaseResponse(BaseModel):
    """面向申請人的案件檢視。

    刻意不含 assessment（初步建議、規則結果、報告）：預審結果只給授權人員
    覆核，不能在正式決定前透過對話介面透露給申請人。內部 case_stage 也不回傳，
    申請人只需要 status 與目前待回答的問題。

    送出後只附上補件提醒：要準備的文件、已由本行紀錄確認的欄位與注意事項。
    比對細節（紀錄數值、不一致內容）只在審核人員的 assessment 中。

    progress 由程式依 status 產生，說明整個信貸流程與目前所在步驟；
    contact_note 只在送出後提供，說明之後如何查詢與聯繫。
    """

    model_config = ConfigDict(extra="forbid")

    application_id: str
    status: WorkflowStatus
    application: ApplicationResponse
    prompt: WorkflowPromptResponse | None = None
    document_requests: list[DocumentRequestResponse] = Field(default_factory=list)
    already_on_file: list[OnFileItemResponse] = Field(default_factory=list)
    applicant_notices: list[str] = Field(default_factory=list)
    progress: list[ProgressStepResponse] = Field(default_factory=list)
    contact_note: str | None = None

    @classmethod
    def from_result(cls, result: WorkflowResult) -> "CustomerCaseResponse":
        assessment = result.assessment or {}
        return cls(
            document_requests=assessment.get("document_requests", []),
            already_on_file=assessment.get("already_on_file", []),
            applicant_notices=assessment.get("applicant_notices", []),
            progress=[
                ProgressStepResponse.model_validate(step, from_attributes=True)
                for step in application_progress(result.status)
            ],
            contact_note=contact_note(result.application_id, result.status),
            application_id=result.application_id,
            status=result.status,
            application=ApplicationResponse.model_validate(result.application),
            prompt=(
                WorkflowPromptResponse.model_validate(result.prompt)
                if result.prompt is not None
                else None
            ),
        )


class HealthResponse(BaseModel):
    status: Literal["ok"]


class PolicySearchBody(BaseModel):
    """一般規範問題的檢索請求；不包含任何申請案件資料。"""

    model_config = ConfigDict(extra="forbid")

    query: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=500),
    ]
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)
    effective_at: date | None = None
    document_types: list[NonEmptyText] | None = Field(
        default=None,
        max_length=10,
    )


class PolicySearchHitResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    document_id: str
    title: str
    issuer: str
    document_type: str
    version: str
    source_url: str
    section_path: str
    content: str
    score: float
    effective_from: date | None
    effective_to: date | None


class PolicySearchResponse(BaseModel):
    """檢索結果與引用來源；證據不足時明確回傳 insufficient_evidence。"""

    model_config = ConfigDict(from_attributes=True)

    status: SearchStatus
    query: str
    hits: list[PolicySearchHitResponse]
    best_score: float | None
    min_score: float
    embedding_model: str
    embedding_revision: str
