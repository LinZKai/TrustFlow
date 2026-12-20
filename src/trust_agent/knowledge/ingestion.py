from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from trust_agent.knowledge.chunking import KnowledgeChunk, chunk_document
from trust_agent.knowledge.documents import (
    KnowledgeDocument,
    load_markdown_document,
)
from trust_agent.knowledge.embeddings import EmbeddingModelInfo, EmbeddingProvider
from trust_agent.knowledge.repository import StoredDocumentState


class IngestionRepository(Protocol):
    def get_document_state(
        self,
        document_id: str,
    ) -> StoredDocumentState | None: ...

    def replace_document(
        self,
        document: KnowledgeDocument,
        chunks: list[KnowledgeChunk],
        vectors: list[list[float]],
        token_counts: list[int],
        model_info: EmbeddingModelInfo,
    ) -> None: ...


@dataclass(frozen=True)
class IngestionFailure:
    path: str
    error: str


@dataclass
class IngestionReport:
    created: int = 0
    updated: int = 0
    skipped: int = 0
    chunks_written: int = 0
    failures: list[IngestionFailure] = field(default_factory=list)


def ingest_directory(
    directory: Path,
    provider: EmbeddingProvider,
    repository: IngestionRepository,
) -> IngestionReport:
    report = IngestionReport()
    loaded: list[tuple[Path, KnowledgeDocument]] = []
    for path in _knowledge_paths(directory):
        try:
            loaded.append((path, load_markdown_document(path)))
        except Exception as exc:  # 每份文件獨立記錄，CLI 最後回傳非零狀態
            report.failures.append(
                IngestionFailure(path=str(path), error=str(exc))
            )

    duplicates = _duplicate_identity_errors(loaded)
    for path, document in loaded:
        if path in duplicates:
            report.failures.append(
                IngestionFailure(path=str(path), error=duplicates[path])
            )
            continue
        try:
            chunks = chunk_document(document)
            state = repository.get_document_state(document.document_id)
            if _is_current(state, document, chunks, provider.info):
                report.skipped += 1
                continue

            texts = [chunk.content for chunk in chunks]
            vectors = provider.embed_documents(texts)
            token_counts = [
                provider.count_document_tokens(text) for text in texts
            ]
            repository.replace_document(
                document,
                chunks,
                vectors,
                token_counts,
                provider.info,
            )
            if state is None:
                report.created += 1
            else:
                report.updated += 1
            report.chunks_written += len(chunks)
        except Exception as exc:  # 每份文件獨立記錄，CLI 最後回傳非零狀態
            report.failures.append(
                IngestionFailure(path=str(path), error=str(exc))
            )
    return report


def validate_directory(directory: Path) -> tuple[int, int]:
    """不載入模型或資料庫，只驗證文件格式、識別碼唯一性與 chunking。"""

    documents = [
        (path, load_markdown_document(path))
        for path in _knowledge_paths(directory)
    ]
    duplicates = _duplicate_identity_errors(documents)
    if duplicates:
        raise ValueError(next(iter(duplicates.values())))
    chunk_count = sum(len(chunk_document(document)) for _, document in documents)
    return len(documents), chunk_count


def _duplicate_identity_errors(
    documents: list[tuple[Path, KnowledgeDocument]],
) -> dict[Path, str]:
    """同一身分出現在多個檔案時，所有相關檔案都不寫入，避免互相覆蓋。"""

    identities = {
        "document_id": lambda document: document.document_id,
        "source_url + version": lambda document: (
            document.source_url,
            document.version,
        ),
    }
    errors: dict[Path, str] = {}
    for label, identity in identities.items():
        groups: dict[object, list[Path]] = defaultdict(list)
        for path, document in documents:
            groups[identity(document)].append(path)
        for paths in groups.values():
            if len(paths) > 1:
                names = "、".join(path.name for path in paths)
                for path in paths:
                    errors.setdefault(path, f"{label} 重複：{names}")
    return errors


def _knowledge_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"知識庫目錄不存在：{directory}")
    paths = sorted(directory.rglob("*.md"))
    if not paths:
        raise ValueError(f"知識庫目錄沒有 Markdown 文件：{directory}")
    return paths


def _is_current(
    state: StoredDocumentState | None,
    document: KnowledgeDocument,
    chunks: list[KnowledgeChunk],
    model_info: EmbeddingModelInfo,
) -> bool:
    return (
        state is not None
        and state.content_hash == document.content_hash
        and state.chunk_count == len(chunks)
        and state.embedding_model == model_info.model_id
        and state.embedding_revision == model_info.revision
    )
