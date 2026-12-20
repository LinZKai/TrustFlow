"""TrustFlow 的版本化知識庫與檢索能力。"""

from trust_agent.knowledge.embeddings import (
    EmbeddingModelInfo,
    EmbeddingProvider,
    EmbeddingSettings,
    LocalEmbeddingGemmaProvider,
)
from trust_agent.knowledge.ingestion import IngestionReport, ingest_directory
from trust_agent.knowledge.repository import KnowledgeRepository
from trust_agent.knowledge.search import (
    KnowledgeIndexUnavailableError,
    KnowledgeService,
    PolicySearchHit,
    PolicySearchResult,
)

__all__ = [
    "EmbeddingModelInfo",
    "EmbeddingProvider",
    "EmbeddingSettings",
    "IngestionReport",
    "KnowledgeIndexUnavailableError",
    "KnowledgeRepository",
    "KnowledgeService",
    "LocalEmbeddingGemmaProvider",
    "PolicySearchHit",
    "PolicySearchResult",
    "ingest_directory",
]
