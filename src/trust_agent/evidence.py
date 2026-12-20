from trust_agent.intake import APPLICATION_FIELDS
from trust_agent.questions import required_fields_for_application
from trust_agent.state import ApplicationField, FieldEvidence, UnderwritingState


# 申請條件是申請人的請求，不是需要驗證的事實，不列入待驗證資料。
APPLICATION_TERM_FIELDS: frozenset[ApplicationField] = frozenset(
    {"requested_amount", "term_months", "loan_purpose"}
)


DATA_READINESS_LABELS = {
    "unverified": "尚未驗證",
    "partially_verified": "部分資料已驗證",
    "verified": "必要資料皆已驗證",
    "attention_required": "資料存在過期或衝突，需人工確認",
}


def customer_declared_evidence(
    evidence_ids: list[str] | None = None,
) -> FieldEvidence:
    """建立申請人自行陳述、尚待驗證的欄位證據。"""

    return {
        "source": "customer_declared",
        "verification_status": "unverified",
        "observed_at": None,
        "evidence_ids": list(evidence_ids or []),
    }


def initialize_field_evidence(state: UnderwritingState) -> dict:
    """替已有值但未附來源的欄位補上保守的預設證據狀態。"""

    field_evidence = {
        field_name: dict(evidence)
        for field_name, evidence in state.get("field_evidence", {}).items()
    }
    application = state["application"]
    for field_name in APPLICATION_FIELDS:
        value = application.get(field_name)
        if value is not None and value != "" and field_name not in field_evidence:
            field_evidence[field_name] = customer_declared_evidence()

    return {"field_evidence": field_evidence}


def assess_data_readiness(state: UnderwritingState) -> dict:
    """根據必要欄位的證據狀態判斷本案資料可信度。"""

    field_evidence = state.get("field_evidence", {})
    required_fields = [
        field_name
        for field_name in required_fields_for_application(state["application"])
        if field_name not in APPLICATION_TERM_FIELDS
    ]
    statuses = {
        field_name: field_evidence.get(
            field_name,
            customer_declared_evidence(),
        )["verification_status"]
        for field_name in required_fields
    }
    fields_requiring_verification = [
        field_name
        for field_name, status in statuses.items()
        if status != "verified"
    ]

    if any(status in {"stale", "conflicting"} for status in statuses.values()):
        data_readiness = "attention_required"
    else:
        verified_count = sum(status == "verified" for status in statuses.values())
        if verified_count == len(required_fields):
            data_readiness = "verified"
        elif verified_count == 0:
            data_readiness = "unverified"
        else:
            data_readiness = "partially_verified"

    assessment = dict(state.get("assessment", {}))
    assessment.update(
        {
            "data_readiness": data_readiness,
            "fields_requiring_verification": fields_requiring_verification,
        }
    )
    return {
        "assessment": assessment,
        "case_stage": "assessing",
    }
