import os
from dataclasses import dataclass
from datetime import date
from typing import Literal, Protocol, Sequence

from trust_agent.knowledge.embeddings import EmbeddingModelInfo, EmbeddingProvider


# 以 google/embeddinggemma-2@f9972ac 與 19 題 retrieval 題組校準：可回答題最低
# 0.750、應拒答題最高 0.714，取兩者之間。樣本小，更換模型或文件後需重新校準。
DEFAULT_MIN_SCORE = 0.73
MAX_TOP_K = 10

SearchStatus = Literal["ok", "insufficient_evidence"]


class KnowledgeIndexUnavailableError(RuntimeError):
    """目前 embedding 模型版本沒有可用索引，不能當成「查無資料」。"""


@dataclass(frozen=True)
class PolicySearchHit:
    chunk_id: str
    document_id: str
    title: str
    issuer: str
    document_type: str
    version: str
    source_url: str
    section_path: str
    content: str
    score: float
    effective_from: date | None
    effective_to: date | None


@dataclass(frozen=True)
class PolicySearchResult:
    """檢索結果；只回傳達到門檻的段落，不負責生成回答。"""

    status: SearchStatus
    query: str
    hits: list[PolicySearchHit]
    best_score: float | None
    min_score: float
    embedding_model: str
    embedding_revision: str


class SearchRepository(Protocol):
    def search_chunks(
        self,
        query_vector: Sequence[float],
        model_info: EmbeddingModelInfo,
        *,
        top_k: int,
        effective_at: date,
        document_types: Sequence[str] | None,
    ) -> list[PolicySearchHit]: ...

    def count_indexed_chunks(self, model_info: EmbeddingModelInfo) -> int: ...


def min_score_from_environment() -> float:
    raw = os.getenv("KNOWLEDGE_MIN_SCORE")
    if raw is None or not raw.strip():
        return DEFAULT_MIN_SCORE
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError("KNOWLEDGE_MIN_SCORE 必須是數字") from exc


class KnowledgeService:
    """規範檢索的產品入口，獨立於申請流程與預審規則。"""

    def __init__(
        self,
        provider: EmbeddingProvider,
        repository: SearchRepository,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> None:
        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score 必須介於 -1 與 1 之間")
        self._provider = provider
        self._repository = repository
        self._min_score = min_score

    def search_policy(
        self,
        query: str,
        top_k: int = 5,
        effective_at: date | None = None,
        document_types: Sequence[str] | None = None,
    ) -> PolicySearchResult:
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k 必須介於 1 與 {MAX_TOP_K} 之間")
        normalized_query = query.strip() if isinstance(query, str) else ""
        if not normalized_query:
            raise ValueError("query 不可為空白")

        model_info = self._provider.info
        candidates = self._repository.search_chunks(
            self._provider.embed_query(normalized_query),
            model_info,
            top_k=top_k,
            effective_at=effective_at or date.today(),
            document_types=list(document_types) if document_types else None,
        )
        if not candidates and self._repository.count_indexed_chunks(model_info) == 0:
            raise KnowledgeIndexUnavailableError(
                "知識庫尚未以目前 embedding 模型版本建立索引，"
                "請先執行 ingestion 或固定 EMBEDDING_MODEL_REVISION"
            )

        # 門檻只判斷「是否有依據」：最佳段落達標才回傳完整 top_k 候選，
        # 由呼叫端依分數與內容選擇引用；逐筆過濾會誤刪排序靠後的正確段落。
        best_score = candidates[0].score if candidates else None
        has_evidence = best_score is not None and best_score >= self._min_score
        return PolicySearchResult(
            status="ok" if has_evidence else "insufficient_evidence",
            query=normalized_query,
            hits=list(candidates) if has_evidence else [],
            best_score=best_score,
            min_score=self._min_score,
            embedding_model=model_info.model_id,
            embedding_revision=model_info.revision,
        )
