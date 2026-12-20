import os
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from trust_agent.state import UnderwritingState


@dataclass(frozen=True)
class DatabaseSettings:
    """PostgreSQL 連線設定；密碼只從執行環境取得。"""

    host: str
    port: int
    database: str
    user: str
    password: str
    sslmode: str

    @classmethod
    def from_environment(cls) -> "DatabaseSettings":
        password = os.getenv("POSTGRES_PASSWORD")
        if not password:
            raise RuntimeError("缺少資料庫環境變數：POSTGRES_PASSWORD")
        try:
            port = int(os.getenv("POSTGRES_PORT", "5432"))
        except ValueError as exc:
            raise RuntimeError("POSTGRES_PORT 必須是整數") from exc
        return cls(
            host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
            port=port,
            database=os.getenv("POSTGRES_DB", "trustflow"),
            user=os.getenv("POSTGRES_USER", "trustflow"),
            password=password,
            sslmode=os.getenv("POSTGRES_SSLMODE", "disable"),
        )

    def connection_string(self) -> str:
        """使用 psycopg 安全組合 conninfo，避免密碼字元破壞 URI。"""

        return make_conninfo(
            host=self.host,
            port=self.port,
            dbname=self.database,
            user=self.user,
            password=self.password,
            sslmode=self.sslmode,
        )


class CaseRepository:
    """保存可查詢的案件快照；LangGraph checkpoint 另行管理。"""

    def __init__(self, settings: DatabaseSettings) -> None:
        self._conninfo = settings.connection_string()

    def setup(self) -> None:
        with psycopg.connect(self._conninfo) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trustflow_cases (
                        application_id TEXT PRIMARY KEY,
                        thread_id TEXT NOT NULL UNIQUE,
                        case_stage TEXT NOT NULL,
                        application JSONB NOT NULL,
                        field_evidence JSONB NOT NULL DEFAULT '{}'::jsonb,
                        assessment JSONB,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                )
                # 既有資料表升級：客戶通路建立的案件記錄登入客戶，用於歸屬檢查。
                cursor.execute(
                    "ALTER TABLE trustflow_cases "
                    "ADD COLUMN IF NOT EXISTS customer_id TEXT"
                )
                cursor.execute(
                    "CREATE INDEX IF NOT EXISTS trustflow_cases_customer_idx "
                    "ON trustflow_cases (customer_id, updated_at DESC)"
                )
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trustflow_conversation_turns (
                        application_id TEXT NOT NULL
                            REFERENCES trustflow_cases(application_id)
                            ON DELETE CASCADE,
                        turn_id TEXT NOT NULL,
                        sequence_no INTEGER NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        question_code TEXT,
                        target_field TEXT,
                        PRIMARY KEY (application_id, turn_id)
                    )
                    """
                )

    def save_case(
        self,
        state: UnderwritingState,
        thread_id: str,
    ) -> None:
        """Upsert 案件快照，並以 turn_id 保存不可變對話來源。"""

        with psycopg.connect(self._conninfo) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO trustflow_cases (
                        application_id,
                        thread_id,
                        case_stage,
                        application,
                        field_evidence,
                        assessment,
                        customer_id
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (application_id) DO UPDATE SET
                        thread_id = EXCLUDED.thread_id,
                        customer_id = EXCLUDED.customer_id,
                        case_stage = EXCLUDED.case_stage,
                        application = EXCLUDED.application,
                        field_evidence = EXCLUDED.field_evidence,
                        assessment = EXCLUDED.assessment,
                        updated_at = NOW()
                    """,
                    (
                        state["application_id"],
                        thread_id,
                        state["case_stage"],
                        Jsonb(state["application"]),
                        Jsonb(state.get("field_evidence", {})),
                        Jsonb(state.get("assessment"))
                        if state.get("assessment") is not None
                        else None,
                        state.get("customer_id"),
                    ),
                )
                turns = state.get("conversation", {}).get("turns", [])
                for sequence_no, turn in enumerate(turns, start=1):
                    cursor.execute(
                        """
                        INSERT INTO trustflow_conversation_turns (
                            application_id,
                            turn_id,
                            sequence_no,
                            role,
                            content,
                            question_code,
                            target_field
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (application_id, turn_id) DO UPDATE SET
                            sequence_no = EXCLUDED.sequence_no,
                            role = EXCLUDED.role,
                            content = EXCLUDED.content,
                            question_code = EXCLUDED.question_code,
                            target_field = EXCLUDED.target_field
                        """,
                        (
                            state["application_id"],
                            turn["turn_id"],
                            sequence_no,
                            turn["role"],
                            turn["content"],
                            turn.get("question_code"),
                            turn.get("target_field"),
                        ),
                    )

    def get_case(self, application_id: str) -> dict[str, Any] | None:
        """取得後台可查詢的案件快照，不直接讀取 checkpoint tables。"""

        with psycopg.connect(
            self._conninfo,
            row_factory=dict_row,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        application_id,
                        thread_id,
                        case_stage,
                        application,
                        field_evidence,
                        assessment,
                        customer_id,
                        created_at,
                        updated_at
                    FROM trustflow_cases
                    WHERE application_id = %s
                    """,
                    (application_id,),
                )
                row = cursor.fetchone()
                return dict(row) if row is not None else None

    def list_recent_thread_ids(self, limit: int = 50) -> list[str]:
        """依更新時間由新到舊列出案件 thread，供審核後台使用。"""

        with psycopg.connect(self._conninfo) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT thread_id FROM trustflow_cases "
                    "ORDER BY updated_at DESC LIMIT %s",
                    (limit,),
                )
                return [str(row[0]) for row in cursor.fetchall()]

    def list_thread_ids_for_customer(self, customer_id: str) -> list[str]:
        """依更新時間由新到舊，列出某位客戶的案件 thread。"""

        with psycopg.connect(self._conninfo) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT thread_id FROM trustflow_cases
                    WHERE customer_id = %s
                    ORDER BY updated_at DESC
                    LIMIT 20
                    """,
                    (customer_id,),
                )
                return [str(row[0]) for row in cursor.fetchall()]

    def delete_case(self, application_id: str) -> None:
        """刪除測試或明確要求移除的案件；對話由 FK cascade 清除。"""

        with psycopg.connect(self._conninfo) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM trustflow_cases WHERE application_id = %s",
                    (application_id,),
                )
