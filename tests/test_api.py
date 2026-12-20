from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from trust_agent.answer_normalizers import AnswerNormalizationError
from trust_agent.api.app import create_app
from trust_agent.service import UnderwritingService


@pytest.fixture
def client() -> TestClient:
    service = UnderwritingService.create(InMemorySaver())
    with TestClient(create_app(service)) as test_client:
        yield test_client


def start_missing_application(client: TestClient) -> dict:
    response = client.post(
        "/v1/applications",
        json={
            "known_application": {
                "requested_amount": 200000,
                "term_months": 24,
                "loan_purpose": "進修",
                "income_source_type": "salaried",
                "employment_tenure_months": 18,
                "employer_name": "信任科技",
            }
        },
    )

    assert response.status_code == 201
    return response.json()


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_default_lifespan_builds_application_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRUSTFLOW_PERSISTENCE", "memory")
    monkeypatch.setenv("TRUSTFLOW_ANSWER_MODE", "strict")

    with TestClient(create_app()) as lifespan_client:
        response = lifespan_client.get("/health")

    assert response.status_code == 200


def test_application_can_start_continue_and_be_queried(
    client: TestClient,
) -> None:
    started = start_missing_application(client)
    application_id = started["application_id"]

    assert application_id.startswith("APP-")
    assert "thread_id" not in started
    assert started["status"] == "awaiting_applicant_input"
    assert started["prompt"]["target_field"] == "monthly_income"

    queried = client.get(f"/v1/applications/{application_id}")
    assert queried.status_code == 200
    assert queried.json() == started

    income_answer = client.post(
        f"/v1/applications/{application_id}/messages",
        json={"message": "55000"},
    )
    assert income_answer.status_code == 200
    assert income_answer.json()["application"]["monthly_income"] == 55_000
    assert income_answer.json()["prompt"]["target_field"] == (
        "monthly_debt_payment"
    )

    debt_answer = client.post(
        f"/v1/applications/{application_id}/messages",
        json={"message": "10000"},
    )
    completed = debt_answer.json()

    assert debt_answer.status_code == 200
    assert completed["status"] == "awaiting_human_review"
    assert completed["prompt"] is None
    assert completed["assessment"]["recommendation"] == "preliminary_pass"


def test_responses_declare_utf8_charset(client: TestClient) -> None:
    # Windows PowerShell 5.1 未見 charset 時會以 ISO-8859-1 解碼中文。
    response = client.get("/health")

    assert response.headers["content-type"] == "application/json; charset=utf-8"


def test_unknown_application_returns_not_found(client: TestClient) -> None:
    response = client.get("/v1/applications/APP-NOT-FOUND")

    assert response.status_code == 404
    assert response.json()["detail"] == "找不到案件：APP-NOT-FOUND"


def test_completed_application_rejects_additional_message(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/applications",
        json={
            "known_application": {
                "requested_amount": 300000,
                "term_months": 36,
                "loan_purpose": "居家修繕",
                "income_source_type": "salaried",
                "employment_tenure_months": 24,
                "monthly_income": 55000,
                "monthly_debt_payment": 12000,
                "employer_name": "信任科技",
            }
        },
    )
    application_id = response.json()["application_id"]

    conflict = client.post(
        f"/v1/applications/{application_id}/messages",
        json={"message": "再補充一些資料"},
    )

    assert response.status_code == 201
    assert response.json()["status"] == "awaiting_human_review"
    assert conflict.status_code == 409


@pytest.mark.parametrize(
    "payload",
    [
        {"unknown": "value"},
        {"known_application": {"unknown_field": "value"}},
        {"known_application": {"requested_amount": 0}},
        {"initial_message": "   "},
    ],
)
def test_start_application_rejects_invalid_body(
    client: TestClient,
    payload: dict,
) -> None:
    response = client.post("/v1/applications", json=payload)

    assert response.status_code == 422


def test_message_rejects_blank_content(client: TestClient) -> None:
    started = start_missing_application(client)

    response = client.post(
        f"/v1/applications/{started['application_id']}/messages",
        json={"message": "   "},
    )

    assert response.status_code == 422


def test_natural_language_start_requires_configured_extractor(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/applications",
        json={"initial_message": "我想申請二十萬元進修"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "案件服務目前無法處理此申請，請稍後再試"
    )


def test_model_retry_uses_dedicated_endpoint() -> None:
    normalizer = Mock()
    normalizer.normalize.side_effect = [
        AnswerNormalizationError("模型暫時無法使用"),
        55_000,
    ]
    service = UnderwritingService.create(
        InMemorySaver(),
        answer_normalizer=normalizer,
    )
    with TestClient(create_app(service)) as retry_client:
        started = start_missing_application(retry_client)
        application_id = started["application_id"]

        paused = retry_client.post(
            f"/v1/applications/{application_id}/messages",
            json={"message": "底薪加津貼約五萬五"},
        )
        retried = retry_client.post(
            f"/v1/applications/{application_id}/retry"
        )

    assert paused.status_code == 200
    assert paused.json()["status"] == "awaiting_system_retry"
    assert paused.json()["prompt"]["prompt_type"] == "model_retry"
    assert retried.status_code == 200
    assert retried.json()["application"]["monthly_income"] == 55_000
    assert retried.json()["prompt"]["target_field"] == (
        "monthly_debt_payment"
    )


def test_unexpected_node_failure_is_retryable_from_checkpoint() -> None:
    normalizer = Mock()
    normalizer.normalize.side_effect = [
        RuntimeError("非預期的節點錯誤"),
        55_000,
    ]
    service = UnderwritingService.create(
        InMemorySaver(),
        answer_normalizer=normalizer,
    )
    with TestClient(
        create_app(service),
        raise_server_exceptions=False,
    ) as failing_client:
        started = start_missing_application(failing_client)
        application_id = started["application_id"]

        failed = failing_client.post(
            f"/v1/applications/{application_id}/messages",
            json={"message": "55000"},
        )
        stalled = failing_client.get(f"/v1/applications/{application_id}")
        rejected = failing_client.post(
            f"/v1/applications/{application_id}/messages",
            json={"message": "55000"},
        )
        retried = failing_client.post(
            f"/v1/applications/{application_id}/retry"
        )

    assert failed.status_code == 500
    assert stalled.json()["status"] == "awaiting_system_retry"
    assert stalled.json()["prompt"] is None
    assert rejected.status_code == 409
    assert retried.status_code == 200
    assert retried.json()["application"]["monthly_income"] == 55_000
    assert retried.json()["prompt"]["target_field"] == (
        "monthly_debt_payment"
    )
    assert normalizer.normalize.call_count == 2


def test_policy_search_is_unavailable_until_enabled(client: TestClient) -> None:
    response = client.post("/v1/policy/search", json={"query": "提前清償"})

    assert response.status_code == 503
    assert response.json()["detail"] == "規範檢索未啟用"


def test_policy_search_returns_citations_and_validates_body() -> None:
    from test_knowledge_search import (
        FakeProvider,
        FakeSearchRepository,
        make_hit,
    )
    from trust_agent.knowledge.search import KnowledgeService

    knowledge_service = KnowledgeService(
        FakeProvider(),
        FakeSearchRepository([make_hit("chunk-a", 0.82)]),
        min_score=0.5,
    )
    app = create_app(
        UnderwritingService.create(InMemorySaver()),
        knowledge_service=knowledge_service,
    )
    with TestClient(app) as search_client:
        found = search_client.post(
            "/v1/policy/search",
            json={"query": "提前還款要付違約金嗎？", "top_k": 3},
        )
        invalid = search_client.post(
            "/v1/policy/search",
            json={"query": "提前清償", "top_k": 0},
        )

    assert found.status_code == 200
    body = found.json()
    assert body["status"] == "ok"
    assert body["hits"][0]["source_url"].startswith("https://law.fsc.gov.tw/")
    assert body["hits"][0]["section_path"].endswith("提前清償")
    assert invalid.status_code == 422
