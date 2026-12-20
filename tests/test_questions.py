from copy import deepcopy

from trust_agent.scenarios import SCENARIOS
from trust_agent.questions import (
    plan_next_question,
    required_fields_for_application,
)


def test_same_application_produces_same_next_question() -> None:
    application = deepcopy(SCENARIOS["adaptive"]["application"])

    first_question = plan_next_question(application)
    second_question = plan_next_question(application)

    assert first_question == second_question
    assert first_question is not None
    assert first_question["code"] == "CORE_INCOME_SOURCE_TYPE"


def test_salaried_income_adds_only_employer_follow_up() -> None:
    application = deepcopy(SCENARIOS["adaptive"]["application"])
    application["income_source_type"] = "salaried"

    question = plan_next_question(application)

    assert question is not None
    assert question["code"] == "SALARIED_EMPLOYER_NAME"
    assert required_fields_for_application(application)[-1] == "employer_name"


def test_self_employed_income_adds_business_follow_ups_in_order() -> None:
    application = deepcopy(SCENARIOS["adaptive"]["application"])
    application["income_source_type"] = "self_employed"

    first_question = plan_next_question(application)
    application["business_scope"] = "餐飲服務"
    second_question = plan_next_question(application)

    assert first_question is not None
    assert first_question["code"] == "SELF_EMPLOYED_BUSINESS_SCOPE"
    assert second_question is not None
    assert second_question["code"] == "SELF_EMPLOYED_OPERATING_MONTHS"
    assert required_fields_for_application(application)[-2:] == (
        "business_scope",
        "business_operating_months",
    )


def test_tenure_question_is_phrased_for_income_type() -> None:
    base = {
        "requested_amount": 100_000,
        "term_months": 12,
        "loan_purpose": "整修老家",
        "employment_tenure_months": None,
    }

    pension = plan_next_question({**base, "income_source_type": "pension"})
    salaried = plan_next_question({**base, "income_source_type": "salaried"})

    # 問法不同，但欄位與題號相同，規則與稽核紀錄不受影響。
    assert pension["question"] == "您開始領取退休金多久了？"
    assert salaried["question"] == "您在目前的工作做多久了？"
    assert pension["code"] == salaried["code"] == "CORE_INCOME_TENURE"
    assert pension["target_field"] == "employment_tenure_months"
