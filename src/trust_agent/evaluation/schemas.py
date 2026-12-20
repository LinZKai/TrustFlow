from pydantic import BaseModel, ConfigDict, Field

from trust_agent.evaluation.follow_up_eval import FollowUpEvalSuite
from trust_agent.evaluation.intake_eval import IntakeEvalSuite
from trust_agent.evaluation.routing_eval import RoutingSuite

from trust_agent.state import (
    ApplicationField,
    ApplicationValue,
    CaseStage,
    DataReadiness,
    Recommendation,
)


class ExtractionCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    message: str
    current_question_field: ApplicationField | None = None
    expected_fields: dict[ApplicationField, ApplicationValue] = Field(
        default_factory=dict
    )
    expect_warning: bool = False
    tags: list[str] = Field(default_factory=list)


class WorkflowCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    known_application: dict[
        ApplicationField,
        ApplicationValue | None,
    ]
    answers: list[str] = Field(default_factory=list)
    expected_question_fields: list[ApplicationField] = Field(
        default_factory=list
    )
    expected_recommendation: Recommendation
    expected_data_readiness: DataReadiness = "unverified"
    expected_case_stage: CaseStage = "awaiting_human_review"
    tags: list[str] = Field(default_factory=list)


class ExtractionCaseResult(BaseModel):
    case_id: str
    expected_fields: dict[ApplicationField, ApplicationValue]
    predicted_fields: dict[ApplicationField, ApplicationValue]
    expected_warning: bool
    warnings: list[str]
    latency_ms: float
    exact_match: bool
    error: str | None = None
    tags: list[str]


class ExtractionMetrics(BaseModel):
    total_cases: int
    model_call_success_rate: float
    field_precision: float
    field_recall: float
    decision_input_accuracy: float
    exact_value_accuracy: float
    unsupported_field_rate: float
    warning_accuracy: float
    exact_case_accuracy: float
    average_latency_ms: float


class ExtractionSuiteResult(BaseModel):
    metrics: ExtractionMetrics
    cases: list[ExtractionCaseResult]


class WorkflowCaseResult(BaseModel):
    case_id: str
    expected_question_fields: list[ApplicationField]
    observed_question_fields: list[ApplicationField]
    expected_recommendation: Recommendation
    observed_recommendation: Recommendation | None
    expected_data_readiness: DataReadiness
    observed_data_readiness: DataReadiness | None
    expected_case_stage: CaseStage
    observed_case_stage: CaseStage | None
    conversation_turns: int
    latency_ms: float
    passed: bool
    error: str | None = None
    tags: list[str]


class WorkflowMetrics(BaseModel):
    total_cases: int
    case_accuracy: float
    question_sequence_accuracy: float
    recommendation_accuracy: float
    data_readiness_accuracy: float
    case_stage_accuracy: float
    average_conversation_turns: float
    average_latency_ms: float


class WorkflowSuiteResult(BaseModel):
    metrics: WorkflowMetrics
    cases: list[WorkflowCaseResult]


class RelevantSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    section: str


class RetrievalCase(BaseModel):
    """relevant 為空代表知識庫不應回答，必須回傳 insufficient_evidence。"""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    query: str
    relevant: list[RelevantSection] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class RetrievalCaseResult(BaseModel):
    case_id: str
    answerable: bool
    status: str | None
    retrieved_sections: list[str]
    first_relevant_rank: int | None
    best_score: float | None
    latency_ms: float
    passed: bool
    error: str | None = None
    tags: list[str]


class RetrievalMetrics(BaseModel):
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    recall_at_k: float
    mrr: float
    no_answer_accuracy: float
    lowest_answerable_best_score: float | None
    highest_unanswerable_best_score: float | None
    average_latency_ms: float


class RetrievalSuiteResult(BaseModel):
    top_k: int
    min_score: float | None
    embedding_model: str | None
    embedding_revision: str | None
    metrics: RetrievalMetrics
    cases: list[RetrievalCaseResult]


class EvaluationReport(BaseModel):
    generated_at: str
    model_name: str | None = None
    structured_output_method: str | None = None
    extraction: ExtractionSuiteResult | None = None
    workflow: WorkflowSuiteResult | None = None
    retrieval: RetrievalSuiteResult | None = None
    follow_up: FollowUpEvalSuite | None = None
    routing: RoutingSuite | None = None
    intake: IntakeEvalSuite | None = None
