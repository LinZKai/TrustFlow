from trust_agent.intake import FIELD_QUESTIONS, REQUIRED_FIELDS
from trust_agent.state import (
    ApplicationData,
    ApplicationField,
    IncomeSourceType,
    QuestionDefinition,
    QuestionKind,
)


CORE_QUESTION_CODES: dict[ApplicationField, str] = {
    "requested_amount": "CORE_REQUESTED_AMOUNT",
    "term_months": "CORE_TERM_MONTHS",
    "loan_purpose": "CORE_LOAN_PURPOSE",
    "income_source_type": "CORE_INCOME_SOURCE_TYPE",
    "employment_tenure_months": "CORE_INCOME_TENURE",
    "monthly_income": "CORE_MONTHLY_INCOME",
    "monthly_debt_payment": "CORE_MONTHLY_DEBT",
}


def _question(
    *,
    code: str,
    kind: QuestionKind,
    target_field: ApplicationField,
    reason: str,
    trigger_code: str,
    question: str | None = None,
) -> QuestionDefinition:
    return {
        "code": code,
        "kind": kind,
        "target_field": target_field,
        "question": question or FIELD_QUESTIONS[target_field],
        "reason": reason,
        "trigger_code": trigger_code,
    }


QUESTION_DEFINITIONS: dict[str, QuestionDefinition] = {
    code: _question(
        code=code,
        kind="core",
        target_field=field_name,
        reason=f"完成必要申請資料：{field_name}",
        trigger_code="MISSING_REQUIRED_FIELD",
    )
    for field_name, code in CORE_QUESTION_CODES.items()
}

QUESTION_DEFINITIONS.update(
    {
        "SALARIED_EMPLOYER_NAME": _question(
            code="SALARIED_EMPLOYER_NAME",
            kind="follow_up",
            target_field="employer_name",
            reason="確認固定受僱收入的主要任職單位",
            trigger_code="INCOME_SOURCE_SALARIED",
        ),
        "SELF_EMPLOYED_BUSINESS_SCOPE": _question(
            code="SELF_EMPLOYED_BUSINESS_SCOPE",
            kind="follow_up",
            target_field="business_scope",
            reason="了解自營收入的業務性質",
            trigger_code="INCOME_SOURCE_SELF_EMPLOYED",
        ),
        "SELF_EMPLOYED_OPERATING_MONTHS": _question(
            code="SELF_EMPLOYED_OPERATING_MONTHS",
            kind="follow_up",
            target_field="business_operating_months",
            reason="了解自營收入來源的持續期間",
            trigger_code="INCOME_SOURCE_SELF_EMPLOYED",
        ),
        "FREELANCE_INCOME_DESCRIPTION": _question(
            code="FREELANCE_INCOME_DESCRIPTION",
            kind="follow_up",
            target_field="income_source_description",
            reason="了解接案或佣金收入的主要來源",
            trigger_code="INCOME_SOURCE_FREELANCE",
            question="請簡短說明您主要的接案或佣金收入來源。",
        ),
        "PENSION_INCOME_DESCRIPTION": _question(
            code="PENSION_INCOME_DESCRIPTION",
            kind="follow_up",
            target_field="income_source_description",
            reason="確認退休後固定收入的主要來源",
            trigger_code="INCOME_SOURCE_PENSION",
            question="請簡短說明您的退休金或其他固定給付來源。",
        ),
        "OTHER_INCOME_DESCRIPTION": _question(
            code="OTHER_INCOME_DESCRIPTION",
            kind="follow_up",
            target_field="income_source_description",
            reason="釐清其他主要收入來源",
            trigger_code="INCOME_SOURCE_OTHER",
        ),
    }
)


# 規則需要的是「收入已持續多久」；依收入類型換成申請人聽得懂的問法，欄位與規則不變。
TENURE_QUESTIONS: dict[IncomeSourceType, str] = {
    "salaried": "您在目前的工作做多久了？",
    "self_employed": "您從事目前這一行多久了？",
    "freelance": "您從事目前的接案或佣金工作多久了？",
    "pension": "您開始領取退休金多久了？",
}
DEFAULT_TENURE_QUESTION = "這份主要收入您目前已經持續多久了？"

INCOME_FOLLOW_UP_CODES: dict[IncomeSourceType, tuple[str, ...]] = {
    "salaried": ("SALARIED_EMPLOYER_NAME",),
    "self_employed": (
        "SELF_EMPLOYED_BUSINESS_SCOPE",
        "SELF_EMPLOYED_OPERATING_MONTHS",
    ),
    "freelance": ("FREELANCE_INCOME_DESCRIPTION",),
    "pension": ("PENSION_INCOME_DESCRIPTION",),
    "other": ("OTHER_INCOME_DESCRIPTION",),
}


def required_fields_for_application(
    application: ApplicationData,
) -> tuple[ApplicationField, ...]:
    """回傳本案目前條件下需要完成的核心與追問欄位。"""

    income_source_type = application.get("income_source_type")
    if income_source_type is None:
        return REQUIRED_FIELDS

    follow_up_fields = tuple(
        QUESTION_DEFINITIONS[code]["target_field"]
        for code in INCOME_FOLLOW_UP_CODES[income_source_type]
    )
    return (*REQUIRED_FIELDS, *follow_up_fields)


def plan_next_question(
    application: ApplicationData,
) -> QuestionDefinition | None:
    """依正式申請資料回傳下一個固定且可稽核的問題。"""

    question_codes = [
        CORE_QUESTION_CODES[field_name]
        for field_name in REQUIRED_FIELDS
        if application.get(field_name) is None
        or application.get(field_name) == ""
    ]

    income_source_type = application.get("income_source_type")
    if income_source_type is not None:
        for code in INCOME_FOLLOW_UP_CODES[income_source_type]:
            target_field = QUESTION_DEFINITIONS[code]["target_field"]
            if (
                application.get(target_field) is None
                or application.get(target_field) == ""
            ):
                question_codes.append(code)

    if not question_codes:
        return None
    question = QUESTION_DEFINITIONS[question_codes[0]].copy()
    if question["target_field"] == "employment_tenure_months":
        question["question"] = TENURE_QUESTIONS.get(
            income_source_type, DEFAULT_TENURE_QUESTION
        )
    return question
