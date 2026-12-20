from datetime import date

import pytest

from trust_agent.knowledge.embeddings import EmbeddingModelInfo
from trust_agent.knowledge.search import (
    KnowledgeIndexUnavailableError,
    KnowledgeService,
    PolicySearchHit,
)


MODEL_INFO = EmbeddingModelInfo(
    model_id="test-embedding-model",
    revision="revision-1",
    dimension=2,
    max_sequence_length=2048,
)


def make_hit(chunk_id: str, score: float) -> PolicySearchHit:
    return PolicySearchHit(
        chunk_id=chunk_id,
        document_id="fsc-unsecured-loan-contract",
        title="消費性無擔保貸款定型化契約應記載事項摘要",
        issuer="金融監督管理委員會",
        document_type="regulation_summary",
        version="2026-11-19-snapshot",
        source_url="https://law.fsc.gov.tw/LawContent.aspx?id=GL000938",
        section_path="消費性無擔保貸款定型化契約 > 提前清償",
        content="提前清償是否需要支付違約金……",
        score=score,
        effective_from=None,
        effective_to=None,
    )


class FakeProvider:
    info = MODEL_INFO

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.6, 0.8]


class FakeSearchRepository:
    def __init__(
        self,
        hits: list[PolicySearchHit],
        indexed_chunks: int = 13,
    ) -> None:
        self.hits = hits
        self.indexed_chunks = indexed_chunks
        self.calls: list[dict] = []

    def search_chunks(self, query_vector, model_info, **kwargs):
        self.calls.append({"model_info": model_info, **kwargs})
        return self.hits[: kwargs["top_k"]]

    def count_indexed_chunks(self, model_info) -> int:
        return self.indexed_chunks


def test_search_returns_all_candidates_once_best_hit_passes_threshold() -> None:
    repository = FakeSearchRepository(
        [make_hit("chunk-a", 0.82), make_hit("chunk-b", 0.41)]
    )
    provider = FakeProvider()
    service = KnowledgeService(provider, repository, min_score=0.5)

    result = service.search_policy(
        "  提前還款要付違約金嗎？ ",
        top_k=3,
        effective_at=date(2026, 11, 20),
        document_types=("regulation_summary",),
    )

    assert result.status == "ok"
    assert [hit.chunk_id for hit in result.hits] == ["chunk-a", "chunk-b"]
    assert result.best_score == 0.82
    assert result.embedding_revision == "revision-1"
    assert provider.queries == ["提前還款要付違約金嗎？"]
    assert repository.calls == [
        {
            "model_info": MODEL_INFO,
            "top_k": 3,
            "effective_at": date(2026, 11, 20),
            "document_types": ["regulation_summary"],
        }
    ]


def test_low_scores_are_reported_as_insufficient_evidence() -> None:
    service = KnowledgeService(
        FakeProvider(),
        FakeSearchRepository([make_hit("chunk-a", 0.31)]),
        min_score=0.5,
    )

    result = service.search_policy("房貸寬限期最長幾年？")

    assert result.status == "insufficient_evidence"
    assert result.hits == []
    assert result.best_score == 0.31


def test_filters_that_exclude_every_document_are_insufficient_evidence() -> None:
    service = KnowledgeService(
        FakeProvider(),
        FakeSearchRepository([], indexed_chunks=13),
    )

    result = service.search_policy(
        "提前清償",
        effective_at=date(2000, 1, 1),
    )

    assert result.status == "insufficient_evidence"
    assert result.best_score is None


def test_missing_index_for_model_revision_is_not_treated_as_no_answer() -> None:
    service = KnowledgeService(
        FakeProvider(),
        FakeSearchRepository([], indexed_chunks=0),
    )

    with pytest.raises(KnowledgeIndexUnavailableError, match="ingestion"):
        service.search_policy("提前清償")


@pytest.mark.parametrize(
    ("query", "top_k", "message"),
    [("   ", 5, "query"), ("提前清償", 0, "top_k"), ("提前清償", 11, "top_k")],
)
def test_search_rejects_invalid_requests(
    query: str,
    top_k: int,
    message: str,
) -> None:
    service = KnowledgeService(FakeProvider(), FakeSearchRepository([]))

    with pytest.raises(ValueError, match=message):
        service.search_policy(query, top_k=top_k)
