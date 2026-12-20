from dataclasses import dataclass, field
from typing import Literal, Mapping

from trust_agent.state import (
    ApplicationData,
    ApplicationField,
    ApplicationValue,
    AssessmentResult,
    BankRecord,
    CaseStage,
    FieldEvidence,
)


WorkflowStatus = Literal[
    "awaiting_applicant_input",
    "awaiting_system_retry",
    "awaiting_human_review",
    "completed",
]

PromptType = Literal[
    "draft_field_question",
    "draft_clarification",
    "application_confirmation",
    "field_question",
    "follow_up_question",
    "model_retry",
]


@dataclass(frozen=True)
class StartApplicationRequest:
    """開始案件所需的外部輸入，不要求呼叫端理解 LangGraph State。"""

    initial_message: str | None = None
    known_application: Mapping[
        ApplicationField,
        ApplicationValue | None,
    ] = field(default_factory=dict)
    application_id: str | None = None
    thread_id: str | None = None
    # 由登入通路帶入；None 代表非客戶通路（例如內部測試或後台建案）。
    customer_id: str | None = None
    bank_records: tuple[BankRecord, ...] = ()


@dataclass(frozen=True)
class WorkflowPrompt:
    """介面層可直接呈現的單一待處理提示。"""

    prompt_type: PromptType
    question: str
    target_field: ApplicationField | None = None
    question_code: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class WorkflowResult:
    """工作流程對外結果；不暴露 checkpoint 或完整內部 State。"""

    application_id: str
    thread_id: str
    status: WorkflowStatus
    case_stage: CaseStage
    application: ApplicationData
    prompt: WorkflowPrompt | None = None
    assessment: AssessmentResult | None = None
    customer_id: str | None = None
    # 只給內部通路（審核人員）使用；客戶檢視不會讀取。
    field_evidence: Mapping[ApplicationField, FieldEvidence] = field(
        default_factory=dict
    )
