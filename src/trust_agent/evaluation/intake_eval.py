"""對話效率評估：以人物設定跑完整申請，比較實際追問題數與表單欄位數。

使用真實的 LLM 萃取、正規化與追問元件，申請人由腳本扮演：依系統問的欄位，
從案例的 answers 取出口語化回答。同時檢查最後的決策欄位是否正確，以及
比對規則觸發的待釐清事項是否符合預期，確認「問得少」不是靠猜。
"""

import time
from datetime import date

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, ConfigDict, Field

from trust_agent.contracts import StartApplicationRequest
from trust_agent.customers import CustomerDirectory
from trust_agent.evaluation.agent_checks import TokenUsage, track_token_usage
from trust_agent.questions import required_fields_for_application
from trust_agent.service import UnderwritingService
from trust_agent.state import ApplicationField, ApplicationValue, IssueCode


EVAL_DATE = date(2026, 11, 22)
MAX_PROMPTS = 20
MAX_RETRIES = 2


class IntakeEvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    session_token: str
    opening_message: str
    # 同一欄位被重問時依序使用下一個回答，可模擬「先岔題、再回答」。
    answers: dict[ApplicationField, str | list[str]] = Field(default_factory=dict)
    clarification_answer: str = "以我前面說的為準。"
    follow_up_answer: str = "沒有其他要補充的。"
    expected_fields: dict[ApplicationField, ApplicationValue]
    expected_issue_codes: list[IssueCode] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class IntakeEvalCaseResult(BaseModel):
    case_id: str
    completed: bool
    form_field_count: int
    field_questions: int
    clarifications: int
    follow_up_questions: int
    applicant_questions: int
    # 含最後的確認摘要；確認不是提問，但仍是一次申請人互動。
    total_interactions: int
    unanswerable_prompts: int
    field_errors: dict[str, str]
    # 系統實際送給申請人的每一則提示，方便判斷失敗原因。
    prompts: list[str]
    expected_issue_codes: list[str]
    observed_issue_codes: list[str]
    passed: bool
    error: str | None
    latency_ms: float
    tags: list[str]


class IntakeOpeningMetrics(BaseModel):
    """同一種開場完整度的案例彙總，避免完整開場拉高整體減少率。"""

    cases: int
    average_form_fields: float
    average_applicant_questions: float
    question_reduction_rate: float


class IntakeEvalMetrics(BaseModel):
    total_cases: int
    completion_rate: float
    pass_rate: float
    average_form_fields: float
    average_applicant_questions: float
    question_reduction_rate: float
    average_total_interactions: float
    by_opening: dict[str, IntakeOpeningMetrics]
    decision_field_accuracy: float
    issue_detection_accuracy: float
    average_latency_ms: float


class IntakeEvalSuite(BaseModel):
    metrics: IntakeEvalMetrics
    token_usage: TokenUsage
    cases: list[IntakeEvalCaseResult]


def _next_answer(
    case: IntakeEvalCase, field: str | None, answer_index: dict[str, int]
) -> str | None:
    """依序取出該欄位的下一個回答；用完後重複最後一個。"""

    answers = case.answers.get(field)
    if answers is None:
        return None
    if isinstance(answers, str):
        return answers
    index = answer_index.get(field, 0)
    answer_index[field] = index + 1
    return answers[min(index, len(answers) - 1)]


def _opening_type(tags: list[str]) -> str:
    return next((tag for tag in tags if tag.endswith("_opening")), "unspecified")


def _opening_metrics(results: list[IntakeEvalCaseResult]) -> IntakeOpeningMetrics:
    form_fields = sum(r.form_field_count for r in results)
    asked = sum(r.applicant_questions for r in results)
    return IntakeOpeningMetrics(
        cases=len(results),
        average_form_fields=form_fields / len(results),
        average_applicant_questions=asked / len(results),
        question_reduction_rate=1 - asked / form_fields if form_fields else 0.0,
    )


def run_intake_case(case: IntakeEvalCase, create_service) -> IntakeEvalCaseResult:
    customer = CustomerDirectory.load_demo().by_session(case.session_token)
    if customer is None:
        raise ValueError(f"{case.case_id} 的 session 不在 demo 客戶名單中")
    service: UnderwritingService = create_service()
    counts = {
        "field": 0,
        "clarification": 0,
        "follow_up": 0,
        "confirmation": 0,
        "unanswerable": 0,
    }
    answer_index: dict[str, int] = {}
    prompts: list[str] = []
    retries = 0
    error = None
    result = None
    started = time.perf_counter()
    try:
        result = service.start_application(
            StartApplicationRequest(
                initial_message=case.opening_message,
                customer_id=customer.customer_id,
                bank_records=customer.bank_records,
            )
        )
        for _ in range(MAX_PROMPTS):
            if result.status == "awaiting_system_retry":
                retries += 1
                if retries > MAX_RETRIES:
                    error = "模型連續失敗，超過重試上限"
                    break
                result = service.retry_application_by_id(result.application_id)
                continue
            if result.status != "awaiting_applicant_input":
                break
            prompt = result.prompt
            prompts.append(prompt.question)
            if prompt.prompt_type == "application_confirmation":
                counts["confirmation"] += 1
                answer = "確認"
            elif prompt.prompt_type == "follow_up_question":
                counts["follow_up"] += 1
                answer = case.follow_up_answer
            elif prompt.prompt_type == "draft_clarification":
                counts["clarification"] += 1
                answer = case.clarification_answer
            else:
                counts["field"] += 1
                answer = _next_answer(case, prompt.target_field, answer_index)
                if answer is None:
                    # 必填欄位會一直重問；直接停下並指出資料集缺少的回答。
                    counts["unanswerable"] += 1
                    error = f"資料集缺少 {prompt.target_field} 的回答"
                    break
            result = service.continue_application_by_id(result.application_id, answer)
        else:
            error = f"超過 {MAX_PROMPTS} 個提示仍未完成"
    except Exception as exc:  # 記錄失敗並繼續其他案例
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = (time.perf_counter() - started) * 1000

    completed = result is not None and result.status == "awaiting_human_review"
    application = result.application if result is not None else {}
    field_errors = {
        field: f"預期 {expected}，實際 {application.get(field)}"
        for field, expected in case.expected_fields.items()
        if application.get(field) != expected
    }
    assessment = (result.assessment or {}) if result is not None else {}
    observed_codes = sorted(i["code"] for i in assessment.get("verification_issues", []))
    applicant_questions = counts["field"] + counts["clarification"] + counts["follow_up"]
    return IntakeEvalCaseResult(
        case_id=case.case_id,
        completed=completed,
        form_field_count=len(required_fields_for_application(application))
        if application
        else 0,
        field_questions=counts["field"],
        clarifications=counts["clarification"],
        follow_up_questions=counts["follow_up"],
        applicant_questions=applicant_questions,
        total_interactions=applicant_questions + counts["confirmation"],
        unanswerable_prompts=counts["unanswerable"],
        field_errors=field_errors,
        prompts=prompts,
        expected_issue_codes=sorted(case.expected_issue_codes),
        observed_issue_codes=observed_codes,
        passed=completed
        and not field_errors
        and observed_codes == sorted(case.expected_issue_codes)
        and error is None,
        error=error,
        latency_ms=latency_ms,
        tags=case.tags,
    )


def run_intake_suite(cases: list[IntakeEvalCase], create_service) -> IntakeEvalSuite:
    with track_token_usage() as usage:
        results = [run_intake_case(case, create_service) for case in cases]

    total = len(results) or 1
    form_fields = sum(r.form_field_count for r in results)
    asked = sum(r.applicant_questions for r in results)
    expected_fields = sum(len(c.expected_fields) for c in cases)
    wrong_fields = sum(len(r.field_errors) for r in results)
    groups: dict[str, list[IntakeEvalCaseResult]] = {}
    for result in results:
        groups.setdefault(_opening_type(result.tags), []).append(result)
    return IntakeEvalSuite(
        metrics=IntakeEvalMetrics(
            total_cases=len(results),
            completion_rate=sum(r.completed for r in results) / total,
            pass_rate=sum(r.passed for r in results) / total,
            average_form_fields=form_fields / total,
            average_applicant_questions=asked / total,
            question_reduction_rate=1 - asked / form_fields if form_fields else 0.0,
            average_total_interactions=sum(r.total_interactions for r in results) / total,
            by_opening={
                name: _opening_metrics(group) for name, group in sorted(groups.items())
            },
            decision_field_accuracy=(
                1 - wrong_fields / expected_fields if expected_fields else 0.0
            ),
            issue_detection_accuracy=sum(
                r.observed_issue_codes == r.expected_issue_codes for r in results
            )
            / total,
            average_latency_ms=sum(r.latency_ms for r in results) / total,
        ),
        token_usage=usage,
        cases=results,
    )


def create_llm_service_factory(settings):
    """每個案例使用新的服務與 checkpoint，避免案例之間互相影響。"""

    from trust_agent.model import (
        create_llm_answer_normalizer,
        create_llm_conversation_extractor,
        create_llm_follow_up_interviewer,
    )

    normalizer = create_llm_answer_normalizer(settings)
    extractor = create_llm_conversation_extractor(settings)
    interviewer = create_llm_follow_up_interviewer(settings)

    def create_service() -> UnderwritingService:
        return UnderwritingService.create(
            InMemorySaver(),
            answer_normalizer=normalizer,
            application_extractor=extractor,
            follow_up_interviewer=interviewer,
            today=lambda: EVAL_DATE,
        )

    return create_service
