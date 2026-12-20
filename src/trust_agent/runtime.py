"""FastAPI 與 MCP server 共用的執行期組裝；兩者只差在對外協定。"""

import os
from contextlib import contextmanager
from typing import Iterator, cast

from trust_agent.answer_normalizers import StrictAnswerNormalizer
from trust_agent.knowledge.search import KnowledgeService
from trust_agent.persistence import PersistenceBackend, open_persistence
from trust_agent.service import UnderwritingService


def persistence_backend() -> PersistenceBackend:
    backend = os.getenv("TRUSTFLOW_PERSISTENCE", "memory").lower()
    if backend not in {"memory", "postgres"}:
        raise RuntimeError(
            "TRUSTFLOW_PERSISTENCE 必須是 memory 或 postgres"
        )
    return cast(PersistenceBackend, backend)


def answer_mode() -> str:
    mode = os.getenv("TRUSTFLOW_ANSWER_MODE", "strict").lower()
    if mode not in {"strict", "llm"}:
        raise RuntimeError("TRUSTFLOW_ANSWER_MODE 必須是 strict 或 llm")
    return mode


def knowledge_search_enabled() -> bool:
    value = os.getenv("TRUSTFLOW_KNOWLEDGE_SEARCH", "disabled").lower()
    if value not in {"enabled", "disabled"}:
        raise RuntimeError(
            "TRUSTFLOW_KNOWLEDGE_SEARCH 必須是 enabled 或 disabled"
        )
    return value == "enabled"


def create_knowledge_service() -> KnowledgeService:
    """載入本機 embedding 模型；規範檢索只讀取已匯入的索引。"""

    # 延遲匯入：未啟用檢索時不需要安裝 rag 額外依賴。
    from trust_agent.database import DatabaseSettings
    from trust_agent.knowledge.embeddings import LocalEmbeddingGemmaProvider
    from trust_agent.knowledge.repository import KnowledgeRepository
    from trust_agent.knowledge.search import min_score_from_environment

    return KnowledgeService(
        LocalEmbeddingGemmaProvider(),
        KnowledgeRepository(DatabaseSettings.from_environment()),
        min_score=min_score_from_environment(),
    )


def optional_knowledge_service() -> KnowledgeService | None:
    return create_knowledge_service() if knowledge_search_enabled() else None


@contextmanager
def open_underwriting_service() -> Iterator[UnderwritingService]:
    """依環境變數建立申請服務，並在結束時關閉 checkpoint 連線。"""

    if answer_mode() == "llm":
        from trust_agent.model import (
            create_llm_answer_normalizer,
            create_llm_conversation_extractor,
            create_llm_follow_up_interviewer,
        )

        answer_normalizer = create_llm_answer_normalizer()
        application_extractor = create_llm_conversation_extractor()
        follow_up_interviewer = create_llm_follow_up_interviewer()
    else:
        answer_normalizer = StrictAnswerNormalizer()
        application_extractor = None
        follow_up_interviewer = None

    with open_persistence(persistence_backend()) as resources:
        yield UnderwritingService.create(
            resources.checkpointer,
            case_repository=resources.case_repository,
            answer_normalizer=answer_normalizer,
            application_extractor=application_extractor,
            follow_up_interviewer=follow_up_interviewer,
        )
