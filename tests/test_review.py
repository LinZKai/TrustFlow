from datetime import date

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from test_verification import KNOWN_C002, PAYROLL, application
from trust_agent.api.app import create_app
from trust_agent.contracts import StartApplicationRequest
from trust_agent.service import UnderwritingService


def submit(service, known, records=(), customer_id=None, answer="沒有變動"):
    result = service.start_application(
        StartApplicationRequest(
            known_application=known,
            bank_records=records,
            customer_id=customer_id,
        )
    )
    while result.status == "awaiting_applicant_input":
        result = service.continue_application_by_id(result.application_id, answer)
    return result.application_id


def make_client():
    service = UnderwritingService.create(
        InMemorySaver(), today=lambda: date(2026, 11, 22)
    )
    ids = {
        "fast": submit(
            service,
            application(requested_amount=150_000, monthly_debt_payment=0),
            (PAYROLL,),
            customer_id="C001",
        ),
        "standard": submit(
            service, application(requested_amount=150_000, monthly_debt_payment=0)
        ),
        "attention": submit(
            service,
            KNOWN_C002,
            (PAYROLL,),
            customer_id="C002",
            answer="<script>alert(1)</script>週末有接案",
        ),
    }
    # 尚在申請中的案件（缺欄位，停在第一題）。
    ids["in_progress"] = service.start_application(
        StartApplicationRequest(known_application={"requested_amount": 100_000})
    ).application_id
    return TestClient(create_app(service=service)), ids


def test_queue_puts_attention_first_and_in_progress_last() -> None:
    client, ids = make_client()

    with client:
        queue = client.get("/v1/review/applications").json()

    assert [item["application_id"] for item in queue] == [
        ids["attention"],
        ids["standard"],
        ids["fast"],
        ids["in_progress"],
    ]
    assert queue[0]["priority_label"] == "優先處理"
    assert queue[0]["customer_name"] == "陳小姐"
    assert queue[0]["issue_count"] == 1
    assert queue[3]["status_label"] == "申請中"
    assert queue[3]["review_priority"] is None


def test_review_case_shows_sources_issues_and_documents() -> None:
    client, ids = make_client()

    with client:
        case = client.get(f"/v1/review/applications/{ids['attention']}").json()

    rows = {row["label"]: row for row in case["fields"]}
    assert rows["平均月收入"]["value"] == "80,000 元"
    assert rows["平均月收入"]["evidence_label"] == "與本行紀錄不一致"
    assert rows["任職單位"]["evidence_label"] == "本行紀錄確認"
    assert rows["申請金額"]["evidence_label"] == "申請條件"
    assert rows["每月債務支出"]["evidence_label"] == "待聯徵確認"
    assert case["recommendation_label"] == "需人工判斷"

    issue = case["issues"][0]
    assert issue["label"] == "月收入與本行紀錄不一致"
    assert "52,000" in issue["detail"]
    # 客戶回答原樣以文字保存；頁面以 textContent 呈現，不會被當成 HTML 執行。
    assert issue["exchanges"][0]["answer"].startswith("<script>")
    assert case["documents"]


def test_review_page_is_served_and_renders_text_safely() -> None:
    client, _ = make_client()

    with client:
        response = client.get("/review")

    assert response.status_code == 200
    assert "TrustFlow 審核後台" in response.text
    assert "innerHTML" not in response.text


def test_unknown_review_case_returns_404() -> None:
    client, _ = make_client()

    with client:
        assert client.get("/v1/review/applications/APP-NONE").status_code == 404
