import os

import psycopg
import pytest

from trust_agent.database import DatabaseSettings
from trust_agent.knowledge.repository import KnowledgeRepository


@pytest.mark.skipif(
    not os.getenv("POSTGRES_PASSWORD"),
    reason="需要本機 PostgreSQL 才執行知識庫整合測試",
)
def test_knowledge_repository_setup_is_idempotent() -> None:
    settings = DatabaseSettings.from_environment()
    repository = KnowledgeRepository(settings)

    repository.setup()
    repository.setup()

    with psycopg.connect(settings.connection_string()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT extname
                FROM pg_extension
                WHERE extname = 'vector'
                """
            )
            assert cursor.fetchone() == ("vector",)

            cursor.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
                  AND tablename IN (
                      'trustflow_knowledge_documents',
                      'trustflow_knowledge_chunks'
                  )
                ORDER BY tablename
                """
            )
            assert cursor.fetchall() == [
                ("trustflow_knowledge_chunks",),
                ("trustflow_knowledge_documents",),
            ]


@pytest.mark.skipif(
    not os.getenv("POSTGRES_PASSWORD"),
    reason="需要本機 PostgreSQL 才執行知識庫整合測試",
)
def test_knowledge_repository_searches_by_cosine_distance() -> None:
    from datetime import date
    from pathlib import Path
    from uuid import uuid4
    from dataclasses import replace

    from trust_agent.knowledge.chunking import chunk_document
    from trust_agent.knowledge.documents import load_markdown_document
    from trust_agent.knowledge.embeddings import EmbeddingModelInfo

    settings = DatabaseSettings.from_environment()
    repository = KnowledgeRepository(settings)
    repository.setup()
    suffix = uuid4().hex[:8]
    source = load_markdown_document(
        Path("data/knowledge/fsc-unsecured-loan-contract.md")
    )
    document = replace(
        source,
        document_id=f"test-search-{suffix}",
        version=f"test-{suffix}",
    )
    chunks = [
        replace(chunk, chunk_id=f"{chunk.chunk_id}-{suffix}")
        for chunk in chunk_document(document)
    ]
    model_info = EmbeddingModelInfo(
        model_id="test-search-model",
        revision=f"rev-{suffix}",
        dimension=768,
        max_sequence_length=2048,
    )

    def unit(index: int) -> list[float]:
        vector = [0.0] * 768
        vector[index] = 1.0
        return vector

    try:
        repository.replace_document(
            document,
            chunks,
            [unit(index) for index in range(len(chunks))],
            [10] * len(chunks),
            model_info,
        )
        hits = repository.search_chunks(
            unit(1),
            model_info,
            top_k=2,
            effective_at=date(2026, 11, 20),
            document_types=["regulation_summary"],
        )
        filtered = repository.search_chunks(
            unit(1),
            model_info,
            top_k=2,
            effective_at=date(2026, 11, 20),
            document_types=["no_such_type"],
        )

        assert [hit.chunk_id for hit in hits][0] == chunks[1].chunk_id
        assert hits[0].score == pytest.approx(1.0)
        assert hits[1].score == pytest.approx(0.0)
        assert filtered == []
        assert repository.count_indexed_chunks(model_info) == len(chunks)
    finally:
        with psycopg.connect(settings.connection_string()) as connection:
            connection.execute(
                "DELETE FROM trustflow_knowledge_documents WHERE document_id = %s",
                (document.document_id,),
            )
