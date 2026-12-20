from trust_agent.evaluation.schemas import (
    ExtractionCaseResult,
    ExtractionMetrics,
    RetrievalCaseResult,
    RetrievalMetrics,
    WorkflowCaseResult,
    WorkflowMetrics,
)
from trust_agent.policy import DECISION_INPUT_FIELDS


def _ratio(
    numerator: int,
    denominator: int,
    *,
    empty_value: float = 0.0,
) -> float:
    """計算比例，並讓每個指標明確定義空集合的語意。"""

    return (
        round(numerator / denominator, 4)
        if denominator
        else empty_value
    )


def calculate_extraction_metrics(
    results: list[ExtractionCaseResult],
) -> ExtractionMetrics:
    expected_fields = 0
    predicted_fields = 0
    matched_fields = 0
    correct_values = 0
    expected_decision_inputs = 0
    correct_decision_inputs = 0
    unsupported_fields = 0

    for result in results:
        expected = result.expected_fields
        predicted = result.predicted_fields
        expected_keys = set(expected)
        predicted_keys = set(predicted)
        overlap = expected_keys & predicted_keys

        expected_fields += len(expected_keys)
        predicted_fields += len(predicted_keys)
        matched_fields += len(overlap)
        unsupported_fields += len(predicted_keys - expected_keys)
        correct_values += sum(
            predicted[field_name] == expected[field_name]
            for field_name in overlap
        )
        expected_case_decision_inputs = (
            expected_keys & DECISION_INPUT_FIELDS
        )
        expected_decision_inputs += len(expected_case_decision_inputs)
        correct_decision_inputs += sum(
            field_name in predicted
            and predicted[field_name] == expected[field_name]
            for field_name in expected_case_decision_inputs
        )

    total_cases = len(results)
    successful = sum(result.error is None for result in results)
    warning_correct = sum(
        bool(result.warnings) == result.expected_warning
        for result in results
    )
    exact_cases = sum(result.exact_match for result in results)
    total_latency = sum(result.latency_ms for result in results)

    return ExtractionMetrics(
        total_cases=total_cases,
        model_call_success_rate=_ratio(successful, total_cases),
        field_precision=_ratio(
            matched_fields,
            predicted_fields,
            empty_value=1.0 if expected_fields == 0 else 0.0,
        ),
        field_recall=_ratio(
            matched_fields,
            expected_fields,
            empty_value=1.0,
        ),
        decision_input_accuracy=_ratio(
            correct_decision_inputs,
            expected_decision_inputs,
            empty_value=1.0,
        ),
        exact_value_accuracy=_ratio(
            correct_values,
            expected_fields,
            empty_value=1.0,
        ),
        unsupported_field_rate=_ratio(
            unsupported_fields,
            predicted_fields,
        ),
        warning_accuracy=_ratio(warning_correct, total_cases),
        exact_case_accuracy=_ratio(exact_cases, total_cases),
        average_latency_ms=round(
            total_latency / total_cases if total_cases else 0.0,
            2,
        ),
    )


def calculate_workflow_metrics(
    results: list[WorkflowCaseResult],
) -> WorkflowMetrics:
    total_cases = len(results)
    question_correct = sum(
        result.observed_question_fields == result.expected_question_fields
        for result in results
    )
    recommendation_correct = sum(
        result.observed_recommendation == result.expected_recommendation
        for result in results
    )
    readiness_correct = sum(
        result.observed_data_readiness == result.expected_data_readiness
        for result in results
    )
    stage_correct = sum(
        result.observed_case_stage == result.expected_case_stage
        for result in results
    )
    total_turns = sum(result.conversation_turns for result in results)
    total_latency = sum(result.latency_ms for result in results)

    return WorkflowMetrics(
        total_cases=total_cases,
        case_accuracy=_ratio(
            sum(result.passed for result in results),
            total_cases,
        ),
        question_sequence_accuracy=_ratio(question_correct, total_cases),
        recommendation_accuracy=_ratio(
            recommendation_correct,
            total_cases,
        ),
        data_readiness_accuracy=_ratio(readiness_correct, total_cases),
        case_stage_accuracy=_ratio(stage_correct, total_cases),
        average_conversation_turns=round(
            total_turns / total_cases if total_cases else 0.0,
            2,
        ),
        average_latency_ms=round(
            total_latency / total_cases if total_cases else 0.0,
            2,
        ),
    )


def calculate_retrieval_metrics(
    results: list[RetrievalCaseResult],
) -> RetrievalMetrics:
    """Recall@K 與 MRR 只計算可回答題；無答案題另以拒答正確率衡量。"""

    answerable = [result for result in results if result.answerable]
    unanswerable = [result for result in results if not result.answerable]
    answerable_scores = [
        result.best_score
        for result in answerable
        if result.best_score is not None
    ]
    unanswerable_scores = [
        result.best_score
        for result in unanswerable
        if result.best_score is not None
    ]
    reciprocal_ranks = sum(
        1 / result.first_relevant_rank
        for result in answerable
        if result.first_relevant_rank is not None
    )
    total_latency = sum(result.latency_ms for result in results)

    return RetrievalMetrics(
        total_cases=len(results),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        recall_at_k=_ratio(
            sum(result.first_relevant_rank is not None for result in answerable),
            len(answerable),
            empty_value=1.0,
        ),
        mrr=(
            round(reciprocal_ranks / len(answerable), 4)
            if answerable
            else 1.0
        ),
        no_answer_accuracy=_ratio(
            sum(result.passed for result in unanswerable),
            len(unanswerable),
            empty_value=1.0,
        ),
        lowest_answerable_best_score=(
            round(min(answerable_scores), 4) if answerable_scores else None
        ),
        highest_unanswerable_best_score=(
            round(max(unanswerable_scores), 4) if unanswerable_scores else None
        ),
        average_latency_ms=round(
            total_latency / len(results) if results else 0.0,
            2,
        ),
    )
