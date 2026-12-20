from time import perf_counter
from typing import Protocol

from langgraph.checkpoint.memory import InMemorySaver

from trust_agent.contracts import StartApplicationRequest
from trust_agent.conversation import ConversationExtractor
from trust_agent.evaluation.metrics import (
    calculate_extraction_metrics,
    calculate_retrieval_metrics,
    calculate_workflow_metrics,
)
from trust_agent.evaluation.schemas import (
    ExtractionCase,
    ExtractionCaseResult,
    ExtractionSuiteResult,
    RetrievalCase,
    RetrievalCaseResult,
    RetrievalSuiteResult,
    WorkflowCase,
    WorkflowCaseResult,
    WorkflowSuiteResult,
)
from trust_agent.intake import FIELD_QUESTIONS
from trust_agent.knowledge.search import PolicySearchResult
from trust_agent.service import UnderwritingService
from trust_agent.state import ApplicationField, QuestionDefinition


def _question_context(
    field_name: ApplicationField | None,
) -> QuestionDefinition | None:
    if field_name is None:
        return None
    return {
        "code": "EVALUATION_CONTEXT",
        "kind": "core",
        "target_field": field_name,
        "question": FIELD_QUESTIONS[field_name],
        "reason": "評估簡短回答的問題上下文",
        "trigger_code": "EVALUATION",
    }


def run_extraction_suite(
    cases: list[ExtractionCase],
    extractor: ConversationExtractor,
) -> ExtractionSuiteResult:
    results: list[ExtractionCaseResult] = []
    for case in cases:
        started_at = perf_counter()
        predicted_fields = {}
        warnings: list[str] = []
        error = None
        try:
            extracted = extractor.extract(
                case.message,
                f"evaluation:{case.case_id}",
                _question_context(case.current_question_field),
            )
            predicted_fields = {
                update["field_name"]: update["value"]
                for update in extracted.updates
            }
            warnings = extracted.warnings
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (perf_counter() - started_at) * 1000
        exact_match = (
            error is None
            and predicted_fields == case.expected_fields
            and bool(warnings) == case.expect_warning
        )
        results.append(
            ExtractionCaseResult(
                case_id=case.case_id,
                expected_fields=case.expected_fields,
                predicted_fields=predicted_fields,
                expected_warning=case.expect_warning,
                warnings=warnings,
                latency_ms=round(latency_ms, 2),
                exact_match=exact_match,
                error=error,
                tags=case.tags,
            )
        )
    return ExtractionSuiteResult(
        metrics=calculate_extraction_metrics(results),
        cases=results,
    )


def run_workflow_suite(
    cases: list[WorkflowCase],
) -> WorkflowSuiteResult:
    results: list[WorkflowCaseResult] = []
    for case in cases:
        started_at = perf_counter()
        observed_questions = []
        observed_recommendation = None
        observed_readiness = None
        observed_stage = None
        error = None
        try:
            service = UnderwritingService.create(InMemorySaver())
            result = service.start_application(
                StartApplicationRequest(
                    known_application=case.known_application,
                    application_id=f"EVAL-{case.case_id}",
                    thread_id=f"evaluation-{case.case_id}",
                )
            )
            answer_index = 0
            while result.status == "awaiting_applicant_input":
                if result.prompt is None or result.prompt.target_field is None:
                    raise RuntimeError("流程等待輸入但沒有可評估的目標欄位")
                observed_questions.append(result.prompt.target_field)
                if answer_index >= len(case.answers):
                    raise RuntimeError("評估案例缺少預期問題的回答")
                result = service.continue_application(
                    result.thread_id,
                    case.answers[answer_index],
                )
                answer_index += 1

            if answer_index != len(case.answers):
                raise RuntimeError("評估案例包含未使用的回答")
            observed_stage = result.case_stage
            if result.assessment is not None:
                observed_recommendation = result.assessment["recommendation"]
                observed_readiness = result.assessment["data_readiness"]
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        passed = (
            error is None
            and observed_questions == case.expected_question_fields
            and observed_recommendation == case.expected_recommendation
            and observed_readiness == case.expected_data_readiness
            and observed_stage == case.expected_case_stage
        )
        results.append(
            WorkflowCaseResult(
                case_id=case.case_id,
                expected_question_fields=case.expected_question_fields,
                observed_question_fields=observed_questions,
                expected_recommendation=case.expected_recommendation,
                observed_recommendation=observed_recommendation,
                expected_data_readiness=case.expected_data_readiness,
                observed_data_readiness=observed_readiness,
                expected_case_stage=case.expected_case_stage,
                observed_case_stage=observed_stage,
                conversation_turns=len(observed_questions),
                latency_ms=round((perf_counter() - started_at) * 1000, 2),
                passed=passed,
                error=error,
                tags=case.tags,
            )
        )
    return WorkflowSuiteResult(
        metrics=calculate_workflow_metrics(results),
        cases=results,
    )


class PolicySearcher(Protocol):
    def search_policy(
        self,
        query: str,
        top_k: int = 5,
    ) -> PolicySearchResult: ...


def _section_key(document_id: str, section: str) -> str:
    return f"{document_id}#{section}"


def run_retrieval_suite(
    cases: list[RetrievalCase],
    searcher: PolicySearcher,
    top_k: int = 5,
) -> RetrievalSuiteResult:
    """以產品實際門檻評估檢索；可回答題看命中，無答案題看是否拒答。"""

    results: list[RetrievalCaseResult] = []
    observed: PolicySearchResult | None = None
    for case in cases:
        relevant = {
            _section_key(item.document_id, item.section)
            for item in case.relevant
        }
        started_at = perf_counter()
        retrieved: list[str] = []
        status = None
        best_score = None
        error = None
        try:
            observed = searcher.search_policy(case.query, top_k=top_k)
            status = observed.status
            best_score = observed.best_score
            retrieved = [
                _section_key(
                    hit.document_id,
                    hit.section_path.split(" > ")[-1],
                )
                for hit in observed.hits
            ]
        except Exception as exc:
            error = str(exc)
        latency_ms = round((perf_counter() - started_at) * 1000, 2)

        first_relevant_rank = next(
            (
                rank
                for rank, key in enumerate(retrieved, start=1)
                if key in relevant
            ),
            None,
        )
        passed = error is None and (
            first_relevant_rank is not None
            if relevant
            else status == "insufficient_evidence"
        )
        results.append(
            RetrievalCaseResult(
                case_id=case.case_id,
                answerable=bool(relevant),
                status=status,
                retrieved_sections=retrieved,
                first_relevant_rank=first_relevant_rank,
                best_score=best_score,
                latency_ms=latency_ms,
                passed=passed,
                error=error,
                tags=case.tags,
            )
        )

    return RetrievalSuiteResult(
        top_k=top_k,
        min_score=observed.min_score if observed else None,
        embedding_model=observed.embedding_model if observed else None,
        embedding_revision=observed.embedding_revision if observed else None,
        metrics=calculate_retrieval_metrics(results),
        cases=results,
    )
