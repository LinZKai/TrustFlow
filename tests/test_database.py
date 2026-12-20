from copy import deepcopy
import os
from uuid import uuid4

from langgraph.types import Command
from psycopg.conninfo import conninfo_to_dict
import pytest

from trust_agent.database import DatabaseSettings
from trust_agent.persistence import open_persistence
from trust_agent.scenarios import SCENARIOS
from trust_agent.workflow import build_underwriting_graph


def test_database_settings_require_password(monkeypatch) -> None:
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)

    with pytest.raises(
        RuntimeError,
        match="POSTGRES_PASSWORD",
    ):
        DatabaseSettings.from_environment()


def test_database_settings_safely_encode_connection_values() -> None:
    settings = DatabaseSettings(
        host="127.0.0.1",
        port=5432,
        database="trustflow",
        user="trustflow",
        password="local password with symbols !@#",
        sslmode="disable",
    )

    parsed = conninfo_to_dict(settings.connection_string())

    assert parsed["dbname"] == "trustflow"
    assert parsed["user"] == "trustflow"
    assert parsed["password"] == "local password with symbols !@#"


@pytest.mark.skipif(
    not os.getenv("POSTGRES_PASSWORD"),
    reason="需要本機 PostgreSQL 才執行持久化整合測試",
)
def test_postgres_checkpoint_survives_new_connection() -> None:
    unique_id = uuid4().hex
    application_id = f"APP-TEST-{unique_id[:8]}"
    thread_id = f"postgres-resume-{unique_id}"
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = deepcopy(SCENARIOS["missing"])
    initial_state["application_id"] = application_id

    with open_persistence("postgres") as first_resources:
        first_graph = build_underwriting_graph(first_resources.checkpointer)
        first_pause = first_graph.invoke(initial_state, config=config)
        first_resources.case_repository.save_case(first_pause, thread_id)
        assert first_pause["__interrupt__"][0].value["field"] == (
            "monthly_income"
        )

    with open_persistence("postgres") as second_resources:
        second_graph = build_underwriting_graph(second_resources.checkpointer)
        snapshot = second_graph.get_state(config)
        assert snapshot.interrupts[0].value["field"] == "monthly_income"

        second_pause = second_graph.invoke(
            Command(resume="55000"),
            config=config,
        )
        second_resources.case_repository.save_case(second_pause, thread_id)
        saved_case = second_resources.case_repository.get_case(application_id)

        assert second_pause["application"]["monthly_income"] == 55_000
        assert second_pause["__interrupt__"][0].value["field"] == (
            "monthly_debt_payment"
        )
        assert saved_case is not None
        assert saved_case["application"]["monthly_income"] == 55_000

        second_resources.checkpointer.delete_thread(thread_id)
        second_resources.case_repository.delete_case(application_id)
