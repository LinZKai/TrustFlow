from typing import Literal, NotRequired, TypedDict


ApplicationField = Literal[
    "requested_amount",
    "term_months",
    "loan_purpose",
    "income_source_type",
    "employment_tenure_months",
    "monthly_income",
    "monthly_debt_payment",
    "employer_name",
    "business_scope",
    "business_operating_months",
    "income_source_description",
]


IncomeSourceType = Literal[
    "salaried",
    "self_employed",
    "freelance",
    "pension",
    "other",
]


ApplicationValue = str | int


class ApplicationData(TypedDict):
    """唯一的正式申請資料來源。"""

    requested_amount: int | None
    term_months: int | None
    loan_purpose: str | None
    income_source_type: IncomeSourceType | None
    employment_tenure_months: int | None
    monthly_income: int | None
    monthly_debt_payment: int | None
    employer_name: NotRequired[str | None]
    business_scope: NotRequired[str | None]
    business_operating_months: NotRequired[int | None]
    income_source_description: NotRequired[str | None]


class ConversationTurn(TypedDict):
    """一筆不可變的申請對話紀錄。"""

    turn_id: str
    role: Literal["user", "assistant"]
    content: str
    question_code: NotRequired[str]
    target_field: NotRequired[ApplicationField]


class ConversationState(TypedDict):
    """對話紀錄與下一筆待處理的使用者回合。"""

    turns: list[ConversationTurn]
    pending_turn_id: str | None


class CandidateFieldUpdate(TypedDict):
    """從單一對話回合萃取、尚未經申請人確認的欄位。"""

    field_name: ApplicationField
    value: ApplicationValue
    source_quote: str
    turn_id: str


class DraftField(TypedDict):
    """草稿值與支持該值的原始對話。"""

    value: ApplicationValue
    turn_id: str | None
    source_quote: str | None


class DraftState(TypedDict):
    """尚未由申請人確認的資料。"""

    fields: dict[ApplicationField, DraftField]
    warnings: list[str]
    # 連續要求申請人釐清的次數；達上限後改由固定欄位問題詢問。
    clarification_rounds: NotRequired[int]


QuestionKind = Literal["core", "follow_up"]


class QuestionDefinition(TypedDict):
    """可稽核且能由前端直接呈現的問題定義。"""

    code: str
    kind: QuestionKind
    target_field: ApplicationField
    question: str
    reason: str
    trigger_code: str


class InterviewState(TypedDict):
    """目前正在進行的單一訪談互動。"""

    current_question: QuestionDefinition | None
    pending_answer: str | None
    pending_answer_turn_id: str | None


EvidenceSource = Literal[
    "customer_declared",
    "bank_record",
    "document_verified",
    "external_credit",
    "derived",
]


VerificationStatus = Literal[
    "unverified",
    "pending_verification",
    "verified",
    "stale",
    "conflicting",
]


class FieldEvidence(TypedDict):
    """單一申請欄位的來源與驗證狀態，不重複保存欄位值。"""

    source: EvidenceSource
    verification_status: VerificationStatus
    observed_at: str | None
    evidence_ids: list[str]


BankRecordType = Literal[
    "payroll_deposit",
    "pension_deposit",
    "own_bank_loan",
]


class BankRecord(TypedDict):
    """登入客戶在本行既有的紀錄，只作為比對佐證，不直接寫入申請資料。

    own_bank_loan 的 monthly_debt_payment 只涵蓋本行貸款；他行債務須經聯徵。
    """

    record_id: str
    record_type: BankRecordType
    observed_at: str
    facts: dict[ApplicationField, ApplicationValue]


IssueCode = Literal[
    "income_mismatch",
    "employer_changed",
    "record_stale",
    "debt_understated",
    "income_type_mismatch",
]


class FollowUpExchange(TypedDict):
    """一次釐清追問與申請人的回答。"""

    question: str
    answer: str
    answer_turn_id: str


class VerificationIssue(TypedDict):
    """申請資料與本行紀錄比對後，需要處理的單一待釐清事項。

    reviewer_detail 含紀錄數值，只給審核人員；對申請人的追問由 issue code 對應的
    中性主題產生，不會帶出紀錄內容。
    """

    code: IssueCode
    field_name: ApplicationField
    record_id: str
    reviewer_detail: str
    resolution: Literal["follow_up", "reviewer"]
    status: Literal["open", "closed"]
    exchanges: list[FollowUpExchange]
    applicant_note: str | None


class VerificationState(TypedDict):
    """比對結果與目前等待回答的釐清追問。"""

    issues: list[VerificationIssue]
    pending_issue_index: int | None
    pending_question: str | None


class DocumentRequest(TypedDict):
    """提醒申請人準備的文件；只提醒，不處理上傳或驗證。"""

    document: str
    fields: list[ApplicationField]
    reason: str


class OnFileItem(TypedDict):
    """已由本行紀錄佐證、申請人不需另外提供的欄位。"""

    field_name: ApplicationField
    source_label: str


DataReadiness = Literal[
    "unverified",
    "partially_verified",
    "verified",
    "attention_required",
]


Recommendation = Literal[
    "preliminary_pass",
    "needs_review",
    "preliminary_decline",
]


# 審核分流：決定行員處理的先後與深度，不是核貸決定；每件案件仍由人簽核。
ReviewPriority = Literal["fast_track", "standard", "attention"]


class AssessmentResult(TypedDict):
    """一次預審執行產生的結構化結果與呈現內容。"""

    data_readiness: DataReadiness
    fields_requiring_verification: list[ApplicationField]
    rule_findings: list[str]
    recommendation: Recommendation
    document_requests: NotRequired[list[DocumentRequest]]
    already_on_file: NotRequired[list[OnFileItem]]
    applicant_notices: NotRequired[list[str]]
    verification_issues: NotRequired[list[VerificationIssue]]
    review_priority: NotRequired[ReviewPriority]
    priority_reasons: NotRequired[list[str]]
    report_text: NotRequired[str]


ErrorCategory = Literal[
    "input_validation",
    "answer_normalization",
    "conversation_extraction",
]


class WorkflowError(TypedDict):
    """流程內唯一的結構化錯誤通道。"""

    category: ErrorCategory
    message: str
    retryable: bool


CaseStage = Literal[
    "collecting_draft",
    "awaiting_confirmation",
    "collecting_missing_fields",
    "assessing",
    "awaiting_human_review",
]


class UnderwritingState(TypedDict):
    """LangGraph 節點共享狀態；每類資料只有一個來源。"""

    application_id: str
    case_stage: CaseStage
    application: ApplicationData
    customer_id: NotRequired[str | None]
    bank_records: NotRequired[list[BankRecord]]
    conversation: NotRequired[ConversationState]
    draft: NotRequired[DraftState | None]
    interview: NotRequired[InterviewState]
    field_evidence: NotRequired[dict[ApplicationField, FieldEvidence]]
    verification: NotRequired[VerificationState]
    assessment: NotRequired[AssessmentResult]
    workflow_error: NotRequired[WorkflowError | None]
