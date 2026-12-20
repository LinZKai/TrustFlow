from trust_agent.state import (
    ApplicationData,
    ApplicationField,
    AssessmentResult,
    FieldEvidence,
    ReviewPriority,
    UnderwritingState,
)


# 預審建議直接使用的申請欄位；評估層以此計算決策輸入正確率。
DECISION_INPUT_FIELDS: frozenset[ApplicationField] = frozenset(
    {
        "requested_amount",
        "employment_tenure_months",
        "monthly_income",
        "monthly_debt_payment",
    }
)


# 示範值：快速通道的金額上限。實際門檻屬銀行內部政策。
FAST_TRACK_MAX_AMOUNT = 200_000

DATA_ATTENTION_FINDING = (
    "申請資料與本行紀錄不一致或紀錄已過期，規則結果需人工確認資料後才能採用"
)


def evaluate_rules(state: UnderwritingState) -> dict:
    """套用目前的產品預審規則並產生初步建議。"""

    application = state["application"]
    requested_amount = application["requested_amount"]
    employment_tenure = application["employment_tenure_months"]
    monthly_income = application["monthly_income"]
    monthly_debt = application["monthly_debt_payment"]

    assert requested_amount is not None
    assert employment_tenure is not None
    assert monthly_income is not None
    assert monthly_debt is not None

    decline_reasons: list[str] = []
    review_reasons: list[str] = []
    if requested_amount > 500_000:
        decline_reasons.append("申請金額超過目前產品上限 500,000 元")
    if monthly_income <= 0:
        decline_reasons.append("月收入必須大於 0")
    elif monthly_debt / monthly_income > 0.5:
        decline_reasons.append("既有每月負債支出超過月收入的 50%")
    if employment_tenure < 6:
        review_reasons.append("目前工作年資未滿 6 個月，需人工確認收入穩定性")

    # 資料與本行紀錄不一致或紀錄過期時，規則是以未確認的數字計算的；
    # 不能讓這種結果呈現為「初步通過」。拒絕本來就交由人工覆核，只補充原因。
    if state.get("assessment", {}).get("data_readiness") == "attention_required":
        review_reasons.append(DATA_ATTENTION_FINDING)

    if decline_reasons:
        recommendation = "preliminary_decline"
        findings = decline_reasons + review_reasons
    elif review_reasons:
        recommendation = "needs_review"
        findings = review_reasons
    else:
        recommendation = "preliminary_pass"
        findings = ["未命中目前產品的拒絕或人工審查條件"]

    assessment = dict(state.get("assessment", {}))
    assessment.update(
        {
            "rule_findings": findings,
            "recommendation": recommendation,
        }
    )
    priority, priority_reasons = assign_review_priority(
        application,
        state.get("field_evidence", {}),
        assessment,
    )
    assessment["review_priority"] = priority
    assessment["priority_reasons"] = priority_reasons
    return {"assessment": assessment}


def assign_review_priority(
    application: ApplicationData,
    field_evidence: dict[ApplicationField, FieldEvidence],
    assessment: AssessmentResult,
) -> tuple[ReviewPriority, list[str]]:
    """依固定條件分流，讓行員把時間花在需要判斷的案件上。

    這裡只決定處理順序，不做核貸決定：快速通道的案件同樣由人簽核。
    """

    if (
        assessment["recommendation"] != "preliminary_pass"
        or assessment.get("data_readiness") == "attention_required"
        or assessment.get("verification_issues")
    ):
        reasons = ["規則判斷需人工確認，或有待釐清事項"]
        return "attention", reasons

    # 收入與任職資料都要有本行紀錄佐證，才不必逐項核對。
    key_fields: list[ApplicationField] = ["monthly_income"]
    if application.get("income_source_type") == "salaried":
        key_fields.append("employer_name")
    unverified = [
        name for name in key_fields
        if field_evidence.get(name, {}).get("verification_status") != "verified"
    ]
    requested_amount = application.get("requested_amount") or 0

    if not unverified and requested_amount <= FAST_TRACK_MAX_AMOUNT:
        return "fast_track", [
            "收入與任職資料已由本行紀錄確認",
            f"申請金額未超過 {FAST_TRACK_MAX_AMOUNT:,} 元",
            "規則通過且沒有待釐清事項；仍需經聯徵確認他行債務後簽核",
        ]
    reasons = []
    if unverified:
        reasons.append("收入或任職資料尚無本行紀錄佐證，需核對補件")
    if requested_amount > FAST_TRACK_MAX_AMOUNT:
        reasons.append(f"申請金額超過 {FAST_TRACK_MAX_AMOUNT:,} 元")
    return "standard", reasons
