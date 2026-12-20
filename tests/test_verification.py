from datetime import date
from unittest.mock import Mock

from langgraph.checkpoint.memory import InMemorySaver

from trust_agent.api.schemas import CustomerCaseResponse
from trust_agent.contracts import StartApplicationRequest
from trust_agent.documents import (
    CREDIT_CHECK_NOTICE,
    EMPLOYMENT_DOCUMENT,
    build_document_checklist,
)
from trust_agent.follow_up import (
    MAX_QUESTIONS_PER_ISSUE,
    FollowUpDecision,
    FollowUpTurn,
    LLMFollowUpInterviewer,
)
from trust_agent.policy import DATA_ATTENTION_FINDING
from trust_agent.service import UnderwritingService
from trust_agent.verification import reconcile_bank_records


AS_OF = date(2026, 11, 22)
PAYROLL = {
    "record_id": "PAY-1",
    "record_type": "payroll_deposit",
    "observed_at": "2026-10-31",
    "facts": {
        "income_source_type": "salaried",
        "monthly_income": 52_000,
        "employer_name": "晨光設計",
    },
}
LOAN = {
    "record_id": "LOAN-1",
    "record_type": "own_bank_loan",
    "observed_at": "2026-11-15",
    "facts": {"monthly_debt_payment": 15_000},
}


def application(**overrides):
    values = {
        "requested_amount": 300_000,
        "term_months": 36,
        "loan_purpose": "進修",
        "income_source_type": "salaried",
        "employment_tenure_months": 24,
        "monthly_income": 55_000,
        "monthly_debt_payment": 20_000,
        "employer_name": "晨光設計股份有限公司",
    }
    values.update(overrides)
    return values


def reconcile(records, **overrides):
    return reconcile_bank_records(application(**overrides), {}, records, AS_OF)


def test_matching_records_verify_fields_without_issues() -> None:
    evidence, issues = reconcile([PAYROLL, LOAN])

    assert issues == []
    # 55,000 與 52,000 差距在 10% 內；公司名稱忽略「股份有限公司」。
    for field in ("monthly_income", "employer_name", "income_source_type"):
        assert evidence[field]["source"] == "bank_record"
        assert evidence[field]["verification_status"] == "verified"
    # 本行貸款已涵蓋，但他行債務仍須聯徵。
    assert evidence["monthly_debt_payment"]["verification_status"] == (
        "pending_verification"
    )


def test_each_mismatch_becomes_an_independent_issue() -> None:
    evidence, issues = reconcile(
        [PAYROLL, LOAN],
        monthly_income=80_000,
        employer_name="北辰半導體",
        income_source_type="self_employed",
        monthly_debt_payment=5_000,
    )

    assert [issue["code"] for issue in issues] == [
        "income_type_mismatch",
        "income_mismatch",
        "employer_changed",
        "debt_understated",
    ]
    assert evidence["monthly_income"]["verification_status"] == "conflicting"
    # 申請人陳述的值不會被紀錄覆蓋；不一致交給審核人員。
    assert evidence["monthly_income"]["source"] == "customer_declared"
    by_code = {issue["code"]: issue for issue in issues}
    assert "52,000" in by_code["income_mismatch"]["reviewer_detail"]
    assert by_code["income_type_mismatch"]["resolution"] == "reviewer"
    assert by_code["income_mismatch"]["resolution"] == "follow_up"


def test_stale_record_is_not_compared_and_asks_about_changes() -> None:
    stale = {**PAYROLL, "observed_at": "2026-03-31"}

    evidence, issues = reconcile([stale], monthly_income=90_000)

    assert [issue["code"] for issue in issues] == ["record_stale"]
    assert evidence["monthly_income"]["verification_status"] == "stale"


def test_without_bank_records_nothing_changes() -> None:
    assert reconcile([]) == ({}, [])


def test_checklist_skips_verified_fields_and_deduplicates_documents() -> None:
    evidence, _ = reconcile([PAYROLL])
    result = build_document_checklist(
        {
            "application_id": "APP-1",
            "case_stage": "assessing",
            "application": application(),
            "field_evidence": evidence,
            "bank_records": [PAYROLL],
        }
    )["assessment"]

    # 收入與任職單位已由薪轉佐證，只剩年資需要在職證明；申請條件不需補件。
    assert result["document_requests"] == [
        {
            "document": EMPLOYMENT_DOCUMENT,
            "fields": ["employment_tenure_months"],
            "reason": "目前沒有本行紀錄可佐證",
        }
    ]
    assert {
        "field_name": "monthly_income",
        "source_label": "本行薪資轉帳紀錄",
    } in result["already_on_file"]
    assert result["applicant_notices"] == [CREDIT_CHECK_NOTICE]


def fake_model(*turns):
    model = Mock()
    structured = Mock()
    model.with_structured_output.return_value = structured
    structured.invoke.side_effect = list(turns)
    return model, structured


def open_issue(exchanges=()):
    return {
        "code": "income_mismatch",
        "field_name": "monthly_income",
        "record_id": "PAY-1",
        "reviewer_detail": "申請人陳述平均月收入：80,000；本行紀錄：52,000",
        "resolution": "follow_up",
        "status": "open",
        "exchanges": list(exchanges),
        "applicant_note": None,
    }


def test_llm_interviewer_never_sees_bank_record_values() -> None:
    model, structured = fake_model(
        FollowUpTurn(action="ask", question="請問您的月收入是否包含獎金或兼職？")
    )

    decision = LLMFollowUpInterviewer(model).next_turn(open_issue(), 80_000, True)

    assert decision == FollowUpDecision(question="請問您的月收入是否包含獎金或兼職？")
    prompt = str(structured.invoke.call_args.args[0])
    assert "52,000" not in prompt and "52000" not in prompt
    assert "80000" in prompt


def test_llm_interviewer_falls_back_to_fixed_question_on_failure() -> None:
    model, _ = fake_model(RuntimeError("model down"))

    decision = LLMFollowUpInterviewer(model).next_turn(open_issue(), 80_000, True)

    assert "兼職" in decision.question


def test_llm_conclusion_keeps_the_applicant_words() -> None:
    answered = open_issue(
        [{"question": "q", "answer": "有接案收入每月約兩萬", "answer_turn_id": "turn-9"}]
    )
    model, _ = fake_model(
        FollowUpTurn(action="conclude", reviewer_note="申請人表示另有接案收入。")
    )

    decision = LLMFollowUpInterviewer(model).next_turn(answered, 80_000, True)

    assert decision.question is None
    assert "申請人表示另有接案收入" in decision.applicant_note
    assert "有接案收入每月約兩萬" in decision.applicant_note


KNOWN_C002 = application(monthly_income=80_000, employer_name="晨光設計")


def make_service(interviewer=None) -> UnderwritingService:
    return UnderwritingService.create(
        InMemorySaver(),
        follow_up_interviewer=interviewer,
        today=lambda: AS_OF,
    )


def test_mismatch_triggers_follow_up_before_submission() -> None:
    service = make_service()
    started = service.start_application(
        StartApplicationRequest(
            known_application=KNOWN_C002,
            customer_id="C002",
            bank_records=(PAYROLL,),
        )
    )

    assert started.status == "awaiting_applicant_input"
    assert started.prompt.prompt_type == "follow_up_question"
    assert started.prompt.target_field == "monthly_income"

    done = service.continue_application_by_id(
        started.application_id, "有固定接案，每月大約兩萬多"
    )

    assert done.status == "awaiting_human_review"
    assert done.application["monthly_income"] == 80_000
    # 依未確認的收入計算會通過，但資料不一致時不能呈現為初步通過。
    assert done.assessment["recommendation"] == "needs_review"
    assert DATA_ATTENTION_FINDING in done.assessment["rule_findings"]
    issue = done.assessment["verification_issues"][0]
    assert issue["status"] == "closed"
    assert "固定接案" in issue["applicant_note"]
    assert "待釐清事項" in done.assessment["report_text"]
    assert "52,000" in done.assessment["report_text"]

    customer_view = CustomerCaseResponse.from_result(done).model_dump_json()
    assert "52,000" not in customer_view and "52000" not in customer_view
    assert "審核人員可能會與您聯繫" in customer_view
    assert "與本行紀錄不同" not in customer_view
    assert "recommendation" not in customer_view


def test_follow_up_stops_after_the_question_limit() -> None:
    interviewer = Mock()
    interviewer.next_turn.return_value = FollowUpDecision(question="還有其他收入嗎？")
    service = make_service(interviewer)
    result = service.start_application(
        StartApplicationRequest(
            known_application=KNOWN_C002, bank_records=(PAYROLL,)
        )
    )

    asked = 0
    while result.status == "awaiting_applicant_input":
        asked += 1
        result = service.continue_application_by_id(result.application_id, "沒有")

    assert asked == MAX_QUESTIONS_PER_ISSUE
    assert result.status == "awaiting_human_review"


def submit(known, records=()):
    service = make_service()
    result = service.start_application(
        StartApplicationRequest(known_application=known, bank_records=records)
    )
    while result.status == "awaiting_applicant_input":
        result = service.continue_application_by_id(result.application_id, "沒有變動")
    return result


def test_verified_small_case_goes_to_fast_track() -> None:
    result = submit(
        application(requested_amount=150_000, monthly_debt_payment=0),
        (PAYROLL,),
    )

    assert result.assessment["recommendation"] == "preliminary_pass"
    assert result.assessment["review_priority"] == "fast_track"
    assert "快速通道" in result.assessment["report_text"]
    # 分流是給行員的資訊，不會出現在申請人看到的內容裡。
    customer_view = CustomerCaseResponse.from_result(result).model_dump_json()
    assert "fast_track" not in customer_view


def test_case_without_bank_records_stays_standard() -> None:
    result = submit(application(requested_amount=150_000, monthly_debt_payment=0))

    assert result.assessment["recommendation"] == "preliminary_pass"
    assert result.assessment["review_priority"] == "standard"


def test_conflicting_case_is_prioritized_for_attention() -> None:
    result = submit(KNOWN_C002, (PAYROLL,))

    assert result.assessment["review_priority"] == "attention"
