from pathlib import Path

import pytest

from trust_agent.conversation import ConversationExtractionResult
from trust_agent.evaluation.datasets import (
    load_extraction_cases,
    load_workflow_cases,
)
from trust_agent.evaluation.metrics import calculate_extraction_metrics
from trust_agent.evaluation.runner import (
    run_extraction_suite,
    run_workflow_suite,
)
from trust_agent.evaluation.schemas import (
    ExtractionCase,
    ExtractionCaseResult,
)


class ScriptedExtractor:
    """測試用萃取器，避免評估框架測試依賴外部模型。"""

    def __init__(
        self,
        responses: dict[str, ConversationExtractionResult],
    ) -> None:
        self.responses = responses
        self.seen_questions = []

    def extract(self, message, turn_id, question=None):
        self.seen_questions.append(question)
        return self.responses[message]


def test_packaged_evaluation_datasets_are_versioned_and_unique() -> None:
    extraction_cases = load_extraction_cases()
    workflow_cases = load_workflow_cases()

    assert len(extraction_cases) == 14
    assert len(workflow_cases) == 10
    assert len({case.case_id for case in extraction_cases}) == 14
    assert len({case.case_id for case in workflow_cases}) == 10
    self_employed = next(
        case
        for case in extraction_cases
        if case.case_id == "EX-004-self-employed"
    )
    assert self_employed.expected_fields["business_scope"] == "餐飲店"


def test_dataset_loader_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    dataset = tmp_path / "duplicates.jsonl"
    dataset.write_text(
        '{"case_id":"duplicate","message":"第一筆"}\n'
        '{"case_id":"duplicate","message":"第二筆"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="重複 case_id"):
        load_extraction_cases(dataset)


def test_extraction_runner_passes_question_context_and_scores_results() -> None:
    cases = [
        ExtractionCase(
            case_id="income-with-context",
            message="大概8萬",
            current_question_field="monthly_income",
            expected_fields={"monthly_income": 80_000},
        ),
        ExtractionCase(
            case_id="ambiguous",
            message="可能5萬也可能7萬",
            expected_fields={},
            expect_warning=True,
        ),
    ]
    extractor = ScriptedExtractor(
        {
            "大概8萬": ConversationExtractionResult(
                updates=[
                    {
                        "field_name": "monthly_income",
                        "value": 80_000,
                        "source_quote": "8萬",
                        "turn_id": "evaluation:income-with-context",
                    }
                ],
                warnings=[],
            ),
            "可能5萬也可能7萬": ConversationExtractionResult(
                updates=[],
                warnings=["無法確認單一金額"],
            ),
        }
    )

    result = run_extraction_suite(cases, extractor)

    assert result.metrics.exact_case_accuracy == 1.0
    assert result.metrics.unsupported_field_rate == 0.0
    assert extractor.seen_questions[0]["target_field"] == "monthly_income"
    assert extractor.seen_questions[1] is None


def test_unsupported_field_rate_is_zero_when_model_returns_no_fields() -> None:
    result = ExtractionCaseResult(
        case_id="empty",
        expected_fields={},
        predicted_fields={},
        expected_warning=False,
        warnings=[],
        latency_ms=1.0,
        exact_match=True,
        tags=[],
    )

    metrics = calculate_extraction_metrics([result])

    assert metrics.field_precision == 1.0
    assert metrics.field_recall == 1.0
    assert metrics.unsupported_field_rate == 0.0


def test_decision_input_accuracy_ignores_descriptive_wording() -> None:
    result = ExtractionCaseResult(
        case_id="descriptive-wording",
        expected_fields={
            "monthly_income": 60_000,
            "business_scope": "餐飲店",
        },
        predicted_fields={
            "monthly_income": 60_000,
            "business_scope": "餐飲業",
        },
        expected_warning=False,
        warnings=[],
        latency_ms=1.0,
        exact_match=False,
        tags=[],
    )

    metrics = calculate_extraction_metrics([result])

    assert metrics.decision_input_accuracy == 1.0
    assert metrics.exact_value_accuracy == 0.5
    assert metrics.exact_case_accuracy == 0.0


def test_packaged_workflow_suite_matches_current_product_contract() -> None:
    result = run_workflow_suite(load_workflow_cases())

    assert result.metrics.total_cases == 10
    assert result.metrics.case_accuracy == 1.0
    assert result.metrics.question_sequence_accuracy == 1.0
    assert result.metrics.recommendation_accuracy == 1.0
    assert all(case.error is None for case in result.cases)


def test_retrieval_dataset_points_to_existing_sections() -> None:
    from trust_agent.evaluation.datasets import load_retrieval_cases
    from trust_agent.knowledge.chunking import chunk_document
    from trust_agent.knowledge.documents import load_markdown_document

    sections = {
        (chunk.document_id, chunk.section_path.split(" > ")[-1])
        for path in Path("data/knowledge").glob("*.md")
        for chunk in chunk_document(load_markdown_document(path))
    }
    cases = load_retrieval_cases()

    assert len(cases) == 19
    assert sum(not case.relevant for case in cases) == 5
    for case in cases:
        for item in case.relevant:
            assert (item.document_id, item.section) in sections, case.case_id


def test_retrieval_runner_scores_hits_and_refusals() -> None:
    from test_knowledge_search import make_hit
    from trust_agent.evaluation.runner import run_retrieval_suite
    from trust_agent.evaluation.schemas import RetrievalCase
    from trust_agent.knowledge.search import PolicySearchResult

    def result(status, hits, best_score):
        return PolicySearchResult(
            status=status,
            query="",
            hits=hits,
            best_score=best_score,
            min_score=0.5,
            embedding_model="test-model",
            embedding_revision="rev-1",
        )

    from dataclasses import replace

    other = replace(make_hit("chunk-b", 0.7), section_path="契約 > 費用")
    responses = {
        "rank-two": result("ok", [other, make_hit("chunk-a", 0.6)], 0.7),
        "missed": result("ok", [other], 0.7),
        "refused": result("insufficient_evidence", [], 0.3),
        "answered": result("ok", [other], 0.55),
    }

    class ScriptedSearcher:
        def search_policy(self, query, top_k=5):
            return responses[query]

    relevant = [{"document_id": "fsc-unsecured-loan-contract", "section": "提前清償"}]
    cases = [
        RetrievalCase(case_id="A", query="rank-two", relevant=relevant),
        RetrievalCase(case_id="B", query="missed", relevant=relevant),
        RetrievalCase(case_id="C", query="refused"),
        RetrievalCase(case_id="D", query="answered"),
    ]

    suite = run_retrieval_suite(cases, ScriptedSearcher(), top_k=3)

    assert [case.passed for case in suite.cases] == [True, False, True, False]
    assert suite.metrics.recall_at_k == 0.5
    assert suite.metrics.mrr == 0.25
    assert suite.metrics.no_answer_accuracy == 0.5
    assert suite.metrics.lowest_answerable_best_score == 0.7
    assert suite.metrics.highest_unanswerable_best_score == 0.55
    assert suite.embedding_revision == "rev-1"
