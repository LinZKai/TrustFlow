from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

import psycopg
from psycopg.types.json import Jsonb

from trust_agent.database import DatabaseSettings
from trust_agent.knowledge.chunking import KnowledgeChunk
from trust_agent.knowledge.documents import KnowledgeDocument
from trust_agent.knowledge.embeddings import DEFAULT_EMBEDDING_DIMENSION
from trust_agent.knowledge.embeddings import EmbeddingModelInfo
from trust_agent.knowledge.search import PolicySearchHit


@dataclass(frozen=True)
class StoredDocumentState:
    content_hash: str
    chunk_count: int
    embedding_model: str | None
    embedding_revision: str | None


class KnowledgeRepository:
    """管理可版本化、可追溯的規範文件與向量段落。"""

    def __init__(self, settings: DatabaseSettings) -> None:
        self._conninfo = settings.connection_string()

    def setup(self) -> None:
        """建立 pgvector extension 與知識庫 schema；可重複執行。"""

        with psycopg.connect(self._conninfo) as connection:
            with connection.cursor() as cursor:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trustflow_knowledge_documents (
                        document_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        source_url TEXT NOT NULL,
                        issuer TEXT NOT NULL,
                        document_type TEXT NOT NULL,
                        version TEXT NOT NULL,
                        effective_from DATE,
                        effective_to DATE,
                        status TEXT NOT NULL DEFAULT 'active'
                            CHECK (status IN ('active', 'superseded', 'draft')),
                        content_hash TEXT NOT NULL
                            CHECK (length(content_hash) = 64),
                        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        UNIQUE (source_url, version),
                        CHECK (
                            effective_to IS NULL
                            OR effective_from IS NULL
                            OR effective_to >= effective_from
                        )
                    )
                    """
                )
                cursor.execute(
                    """
                    ALTER TABLE trustflow_knowledge_documents
                    ADD COLUMN IF NOT EXISTS metadata JSONB
                        NOT NULL DEFAULT '{}'::jsonb
                    """
                )
                cursor.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS trustflow_knowledge_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL
                            REFERENCES trustflow_knowledge_documents(document_id)
                            ON DELETE CASCADE,
                        section_path TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                        content TEXT NOT NULL CHECK (length(content) > 0),
                        content_hash TEXT NOT NULL
                            CHECK (length(content_hash) = 64),
                        embedding vector({DEFAULT_EMBEDDING_DIMENSION}) NOT NULL,
                        embedding_model TEXT NOT NULL,
                        embedding_revision TEXT NOT NULL,
                        token_count INTEGER NOT NULL CHECK (token_count > 0),
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        UNIQUE (document_id, chunk_index)
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                        trustflow_knowledge_documents_status_idx
                    ON trustflow_knowledge_documents (
                        status,
                        effective_from,
                        effective_to
                    )
                    """
                )
                cursor.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                        trustflow_knowledge_chunks_document_idx
                    ON trustflow_knowledge_chunks (document_id)
                    """
                )

    def get_document_state(
        self,
        document_id: str,
    ) -> StoredDocumentState | None:
        with psycopg.connect(self._conninfo) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        document.content_hash,
                        COUNT(chunk.chunk_id),
                        CASE
                            WHEN MIN(chunk.embedding_model)
                                = MAX(chunk.embedding_model)
                            THEN MIN(chunk.embedding_model)
                        END,
                        CASE
                            WHEN MIN(chunk.embedding_revision)
                                = MAX(chunk.embedding_revision)
                            THEN MIN(chunk.embedding_revision)
                        END
                    FROM trustflow_knowledge_documents AS document
                    LEFT JOIN trustflow_knowledge_chunks AS chunk
                        ON chunk.document_id = document.document_id
                    WHERE document.document_id = %s
                    GROUP BY document.document_id, document.content_hash
                    """,
                    (document_id,),
                )
                row = cursor.fetchone()
                if row is None:
                    return None
                return StoredDocumentState(
                    content_hash=row[0],
                    chunk_count=int(row[1]),
                    embedding_model=row[2],
                    embedding_revision=row[3],
                )

    def replace_document(
        self,
        document: KnowledgeDocument,
        chunks: Sequence[KnowledgeChunk],
        vectors: Sequence[Sequence[float]],
        token_counts: Sequence[int],
        model_info: EmbeddingModelInfo,
    ) -> None:
        """在單一 transaction 更新文件並完整替換其 chunks。"""

        if not chunks:
            raise ValueError("文件至少需要一個 chunk")
        if len(chunks) != len(vectors) or len(chunks) != len(token_counts):
            raise ValueError("chunks、vectors 與 token_counts 數量必須一致")
        for vector in vectors:
            if len(vector) != model_info.dimension:
                raise ValueError("vector 維度與 embedding model 不一致")

        np, register_vector = _vector_support()
        with psycopg.connect(self._conninfo) as connection:
            register_vector(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO trustflow_knowledge_documents (
                        document_id,
                        title,
                        source_url,
                        issuer,
                        document_type,
                        version,
                        effective_from,
                        effective_to,
                        status,
                        content_hash,
                        metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (document_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        source_url = EXCLUDED.source_url,
                        issuer = EXCLUDED.issuer,
                        document_type = EXCLUDED.document_type,
                        version = EXCLUDED.version,
                        effective_from = EXCLUDED.effective_from,
                        effective_to = EXCLUDED.effective_to,
                        status = EXCLUDED.status,
                        content_hash = EXCLUDED.content_hash,
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW()
                    """,
                    (
                        document.document_id,
                        document.title,
                        document.source_url,
                        document.issuer,
                        document.document_type,
                        document.version,
                        document.effective_from,
                        document.effective_to,
                        document.status,
                        document.content_hash,
                        Jsonb(
                            {
                                "retrieved_at": document.retrieved_at.isoformat(),
                                **document.metadata,
                            }
                        ),
                    ),
                )
                cursor.execute(
                    "DELETE FROM trustflow_knowledge_chunks WHERE document_id = %s",
                    (document.document_id,),
                )
                cursor.executemany(
                    """
                    INSERT INTO trustflow_knowledge_chunks (
                        chunk_id,
                        document_id,
                        section_path,
                        chunk_index,
                        content,
                        content_hash,
                        embedding,
                        embedding_model,
                        embedding_revision,
                        token_count,
                        metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.document_id,
                            chunk.section_path,
                            chunk.chunk_index,
                            chunk.content,
                            chunk.content_hash,
                            np.asarray(vector, dtype=np.float32),
                            model_info.model_id,
                            model_info.revision,
                            token_count,
                            Jsonb(chunk.metadata),
                        )
                        for chunk, vector, token_count in zip(
                            chunks,
                            vectors,
                            token_counts,
                            strict=True,
                        )
                    ],
                )

    def search_chunks(
        self,
        query_vector: Sequence[float],
        model_info: EmbeddingModelInfo,
        *,
        top_k: int,
        effective_at: date,
        document_types: Sequence[str] | None,
    ) -> list[PolicySearchHit]:
        """以 cosine distance 做 exact search；只搜尋同一模型版本的生效文件。"""

        if len(query_vector) != model_info.dimension:
            raise ValueError("query vector 維度與 embedding model 不一致")
        np, register_vector = _vector_support()
        with psycopg.connect(self._conninfo) as connection:
            register_vector(connection)
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        chunk.chunk_id,
                        chunk.document_id,
                        document.title,
                        document.issuer,
                        document.document_type,
                        document.version,
                        document.source_url,
                        chunk.section_path,
                        chunk.content,
                        1 - (chunk.embedding <=> %(query)s) AS score,
                        document.effective_from,
                        document.effective_to
                    FROM trustflow_knowledge_chunks AS chunk
                    JOIN trustflow_knowledge_documents AS document
                        ON document.document_id = chunk.document_id
                    WHERE document.status = 'active'
                      AND chunk.embedding_model = %(model)s
                      AND chunk.embedding_revision = %(revision)s
                      AND (document.effective_from IS NULL
                           OR document.effective_from <= %(effective_at)s)
                      AND (document.effective_to IS NULL
                           OR document.effective_to >= %(effective_at)s)
                      AND (%(document_types)s::text[] IS NULL
                           OR document.document_type = ANY(%(document_types)s::text[]))
                    ORDER BY chunk.embedding <=> %(query)s, chunk.chunk_id
                    LIMIT %(top_k)s
                    """,
                    {
                        "query": np.asarray(query_vector, dtype=np.float32),
                        "model": model_info.model_id,
                        "revision": model_info.revision,
                        "effective_at": effective_at,
                        "document_types": (
                            list(document_types) if document_types else None
                        ),
                        "top_k": top_k,
                    },
                )
                return [
                    PolicySearchHit(
                        chunk_id=row[0],
                        document_id=row[1],
                        title=row[2],
                        issuer=row[3],
                        document_type=row[4],
                        version=row[5],
                        source_url=row[6],
                        section_path=row[7],
                        content=row[8],
                        score=float(row[9]),
                        effective_from=row[10],
                        effective_to=row[11],
                    )
                    for row in cursor.fetchall()
                ]

    def count_indexed_chunks(self, model_info: EmbeddingModelInfo) -> int:
        with psycopg.connect(self._conninfo) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM trustflow_knowledge_chunks
                    WHERE embedding_model = %s AND embedding_revision = %s
                    """,
                    (model_info.model_id, model_info.revision),
                )
                return int(cursor.fetchone()[0])


def _vector_support() -> tuple[Any, Any]:
    try:
        import numpy as np
        from pgvector.psycopg import register_vector
    except ImportError as exc:
        raise RuntimeError(
            '缺少 pgvector 套件，請執行 pip install -e ".[rag]"'
        ) from exc
    return np, register_vector
