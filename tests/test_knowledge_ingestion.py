from pathlib import Path

import pytest

from trust_agent.knowledge.chunking import KnowledgeChunk
from trust_agent.knowledge.documents import KnowledgeDocument
from trust_agent.knowledge.embeddings import EmbeddingModelInfo
from trust_agent.knowledge.ingestion import ingest_directory, validate_directory
from trust_agent.knowledge.repository import StoredDocumentState


class FakeEmbeddingProvider:
    info = EmbeddingModelInfo(
        model_id="test-embedding-model",
        revision="revision-1",
        dimension=2,
        max_sequence_length=2048,
    )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.6, 0.8] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.6, 0.8]

    def count_document_tokens(self, text: str) -> int:
        return max(1, len(text) // 2)


class FakeKnowledgeRepository:
    def __init__(self) -> None:
        self.states: dict[str, StoredDocumentState] = {}
        self.writes: list[str] = []

    def get_document_state(
        self,
        document_id: str,
    ) -> StoredDocumentState | None:
        return self.states.get(document_id)

    def replace_document(
        self,
        document: KnowledgeDocument,
        chunks: list[KnowledgeChunk],
        vectors: list[list[float]],
        token_counts: list[int],
        model_info: EmbeddingModelInfo,
    ) -> None:
        assert len(chunks) == len(vectors) == len(token_counts)
        self.writes.append(document.document_id)
        self.states[document.document_id] = StoredDocumentState(
            content_hash=document.content_hash,
            chunk_count=len(chunks),
            embedding_model=model_info.model_id,
            embedding_revision=model_info.revision,
        )


def test_ingestion_creates_then_skips_unchanged_documents() -> None:
    repository = FakeKnowledgeRepository()
    provider = FakeEmbeddingProvider()

    first = ingest_directory(Path("data/knowledge"), provider, repository)
    second = ingest_directory(Path("data/knowledge"), provider, repository)

    assert first.created == 3
    assert first.updated == 0
    assert first.skipped == 0
    assert first.chunks_written == 13
    assert first.failures == []
    assert second.created == 0
    assert second.updated == 0
    assert second.skipped == 3
    assert second.chunks_written == 0
    assert second.failures == []
    assert len(repository.writes) == 3


def _copy_knowledge(tmp_path: Path) -> Path:
    for source in Path("data/knowledge").glob("*.md"):
        (tmp_path / source.name).write_text(
            source.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    return tmp_path


def test_ingestion_rebuilds_changed_content_and_model_revision(
    tmp_path: Path,
) -> None:
    directory = _copy_knowledge(tmp_path)
    repository = FakeKnowledgeRepository()
    ingest_directory(directory, FakeEmbeddingProvider(), repository)

    path = directory / "fsc-unsecured-loan-contract.md"
    path.write_text(
        path.read_text(encoding="utf-8") + "\n補充說明。\n",
        encoding="utf-8",
    )
    changed = ingest_directory(directory, FakeEmbeddingProvider(), repository)

    new_revision = FakeEmbeddingProvider()
    new_revision.info = EmbeddingModelInfo(
        model_id="test-embedding-model",
        revision="revision-2",
        dimension=2,
        max_sequence_length=2048,
    )
    reembedded = ingest_directory(directory, new_revision, repository)

    assert (changed.updated, changed.skipped) == (1, 2)
    assert (reembedded.updated, reembedded.skipped) == (3, 0)


def test_ingestion_rejects_duplicate_identity_without_writing(
    tmp_path: Path,
) -> None:
    directory = _copy_knowledge(tmp_path)
    original = (directory / "fsc-unsecured-loan-contract.md").read_text(
        encoding="utf-8"
    )
    (directory / "copy.md").write_text(
        original.replace("2026-11-19-snapshot", "v2"),
        encoding="utf-8",
    )
    (directory / "broken.md").write_text("沒有 front matter", encoding="utf-8")
    repository = FakeKnowledgeRepository()

    report = ingest_directory(directory, FakeEmbeddingProvider(), repository)

    failed = sorted(Path(failure.path).name for failure in report.failures)
    assert failed == ["broken.md", "copy.md", "fsc-unsecured-loan-contract.md"]
    assert "document_id 重複" in report.failures[-1].error
    assert report.created == 2
    assert "fsc-unsecured-loan-contract" not in repository.writes

    (directory / "broken.md").unlink()
    with pytest.raises(ValueError, match="document_id 重複"):
        validate_directory(directory)
