from typing import Any

from trust_agent.state import ApplicationField


REQUIRED_FIELDS: tuple[ApplicationField, ...] = (
    "requested_amount",
    "term_months",
    "loan_purpose",
    "income_source_type",
    "employment_tenure_months",
    "monthly_income",
    "monthly_debt_payment",
)

APPLICATION_FIELDS: tuple[ApplicationField, ...] = (
    *REQUIRED_FIELDS,
    "employer_name",
    "business_scope",
    "business_operating_months",
    "income_source_description",
)

FIELD_QUESTIONS: dict[ApplicationField, str] = {
    "requested_amount": "請問您希望申請的金額是多少元？",
    "term_months": "希望分多少期償還？請輸入月數。",
    "loan_purpose": "請問這筆資金的主要用途是什麼？",
    "income_source_type": (
        "請問您的主要收入來源類型是什麼？"
        "請回答：固定受僱、自營業、接案／佣金、退休金或其他。"
    ),
    "employment_tenure_months": "您目前的工作年資是幾個月？",
    "monthly_income": "請問您目前的平均月收入是多少元？",
    "monthly_debt_payment": "請問您目前每月固定償還的債務金額是多少元？若無請輸入 0。",
    "employer_name": "請問您目前主要任職的單位名稱是什麼？",
    "business_scope": "請問您主要經營什麼類型的業務？",
    "business_operating_months": "請問目前的業務已持續經營幾個月？",
    "income_source_description": "請簡短說明您的主要收入來源。",
}

FIELD_LABELS: dict[ApplicationField, str] = {
    "requested_amount": "申請金額",
    "term_months": "申請期數",
    "loan_purpose": "貸款用途",
    "income_source_type": "主要收入來源類型",
    "employment_tenure_months": "工作年資",
    "monthly_income": "平均月收入",
    "monthly_debt_payment": "每月債務支出",
    "employer_name": "任職單位",
    "business_scope": "主要經營業務",
    "business_operating_months": "業務經營期間",
    "income_source_description": "主要收入來源說明",
}

INTEGER_FIELDS: set[ApplicationField] = {
    "requested_amount",
    "term_months",
    "employment_tenure_months",
    "monthly_income",
    "monthly_debt_payment",
    "business_operating_months",
}

TEXT_FIELDS: set[ApplicationField] = {
    "loan_purpose",
    "employer_name",
    "business_scope",
    "income_source_description",
}

INCOME_SOURCE_ALIASES = {
    "salaried": "salaried",
    "固定受僱": "salaried",
    "受僱": "salaried",
    "上班族": "salaried",
    "self_employed": "self_employed",
    "自營業": "self_employed",
    "自營": "self_employed",
    "freelance": "freelance",
    "接案": "freelance",
    "佣金": "freelance",
    "接案／佣金": "freelance",
    "接案/佣金": "freelance",
    "pension": "pension",
    "退休金": "pension",
    "退休": "pension",
    "other": "other",
    "其他": "other",
}

INCOME_SOURCE_LABELS = {
    "salaried": "固定受僱",
    "self_employed": "自營業",
    "freelance": "接案／佣金",
    "pension": "退休金",
    "other": "其他",
}

FIELD_VALUE_GUIDANCE: dict[ApplicationField, str] = {
    "income_source_type": (
        "只能正規化為 salaried、self_employed、freelance、pension、other 之一；"
        "依序代表固定受僱、自營業、接案／佣金、退休金、其他。"
    ),
}


def _format_month_duration(months: int) -> str:
    years, remaining_months = divmod(months, 12)
    parts = []
    if years:
        parts.append(f"{years} 年")
    if remaining_months or not parts:
        parts.append(f"{remaining_months} 個月")
    return " ".join(parts)


def format_application_value(
    field_name: ApplicationField,
    value: str | int,
) -> str:
    """將內部欄位值轉成申請人可閱讀的文字。"""

    if field_name in {
        "requested_amount",
        "monthly_income",
        "monthly_debt_payment",
    }:
        return f"{int(value):,} 元"
    if field_name == "term_months":
        return f"{int(value)} 期"
    if field_name in {
        "employment_tenure_months",
        "business_operating_months",
    }:
        return _format_month_duration(int(value))
    if field_name == "income_source_type":
        return INCOME_SOURCE_LABELS.get(str(value), str(value))
    return str(value)


def normalize_answer(field_name: ApplicationField, raw_answer: Any) -> str | int:
    """依欄位規格將外部回答轉成 State 使用的型別。"""

    if raw_answer is None:
        raise ValueError("回答不可為空白")

    text = str(raw_answer).strip()
    if not text:
        raise ValueError("回答不可為空白")

    if field_name in TEXT_FIELDS:
        return text

    if field_name == "income_source_type":
        normalized_source = INCOME_SOURCE_ALIASES.get(text.lower())
        if normalized_source is None:
            raise ValueError(
                "請回答固定受僱、自營業、接案／佣金、退休金或其他"
            )
        return normalized_source

    if field_name not in INTEGER_FIELDS:
        raise ValueError(f"不支援的申請欄位：{field_name}")

    normalized_number = text.replace(",", "").replace(" ", "")
    try:
        value = int(normalized_number)
    except ValueError as exc:
        raise ValueError("請輸入整數，例如 55000") from exc

    if value < 0:
        raise ValueError("金額或月數不可小於 0")
    if field_name in {"requested_amount", "term_months"} and value == 0:
        raise ValueError("申請金額與期數必須大於 0")
    return value
