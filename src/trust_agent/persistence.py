import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from trust_agent.database import CaseRepository, DatabaseSettings


PersistenceBackend = Literal["memory", "postgres"]


@dataclass
class PersistenceResources:
    checkpointer: BaseCheckpointSaver
    case_repository: CaseRepository | None


@contextmanager
def open_persistence(
    backend: PersistenceBackend,
) -> Iterator[PersistenceResources]:
    """依執行模式開啟 checkpoint 與案件 repository。"""

    if backend == "memory":
        yield PersistenceResources(
            checkpointer=InMemorySaver(),
            case_repository=None,
        )
        return

    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    settings = DatabaseSettings.from_environment()
    repository = CaseRepository(settings)
    repository.setup()
    # 使用連線池而非單一長連線：資料庫重啟或連線逾時後，取用前的檢查會丟棄
    # 失效連線並重新建立；API／MCP 在多個 thread 執行時也不會共用同一連線。
    with ConnectionPool(
        settings.connection_string(),
        min_size=1,
        max_size=4,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
        check=ConnectionPool.check_connection,
    ) as pool:
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        yield PersistenceResources(
            checkpointer=checkpointer,
            case_repository=repository,
        )
