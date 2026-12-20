"""補件提醒規則：依欄位證據狀態與收入類型，列出申請人需要準備的文件。

只產生提醒，不處理上傳或文件驗證。已由本行紀錄佐證的欄位不需要補件；
同一份文件可涵蓋多個欄位時只列一次。
"""

from trust_agent.customers import RECORD_TYPE_LABELS
from trust_agent.evidence import APPLICATION_TERM_FIELDS
from trust_agent.intake import APPLICATION_FIELDS
from trust_agent.questions import required_fields_for_application
from trust_agent.state import (
    ApplicationField,
    DocumentRequest,
    IncomeSourceType,
    OnFileItem,
    UnderwritingState,
)


INCOME_DOCUMENTS: dict[IncomeSourceType, str] = {
    "salaried": "近 3 個月薪資單或扣繳憑單",
    "self_employed": "近一年綜合所得稅申報資料或營業收入證明",
    "freelance": "近 6 個月收入入帳明細或扣繳憑單",
    "pension": "退休金核定或撥款證明",
    "other": "收入來源證明文件",
}
EMPLOYMENT_DOCUMENT = "在職證明（載明到職日）"
BUSINESS_DOCUMENT = "營業登記或商業登記證明"

# 申請條件不需驗證；收入類型由收入文件一併佐證。
NO_DOCUMENT_FIELDS: frozenset[ApplicationField] = APPLICATION_TERM_FIELDS | {
    "income_source_type"
}

CREDIT_CHECK_NOTICE = "每月債務將在審核時經您同意查詢聯徵，不需要另外提供文件。"
# 給申請人看的提醒不透露比對結果，只說明可能會被聯繫。
CONFLICT_NOTICE = "審核人員可能會與您聯繫，確認部分申請資料。"

_REASONS = {
    "unverified": "目前沒有本行紀錄可佐證",
    "pending_verification": "目前沒有本行紀錄可佐證",
    "stale": "本行紀錄已超過 6 個月",
    "conflicting": "需要文件協助確認",
}


def document_for(
    field_name: ApplicationField,
    income_source_type: IncomeSourceType | None,
) -> str | None:
    if field_name in NO_DOCUMENT_FIELDS or field_name == "monthly_debt_payment":
        return None
    income_type = income_source_type or "other"
    if field_name in {"monthly_income", "income_source_description"}:
        return INCOME_DOCUMENTS[income_type]
    if field_name in {"business_scope", "business_operating_months"}:
        return BUSINESS_DOCUMENT
    if field_name in {"employment_tenure_months", "employer_name"}:
        if income_type == "salaried":
            return EMPLOYMENT_DOCUMENT
        if income_type == "self_employed":
            return BUSINESS_DOCUMENT
        return INCOME_DOCUMENTS[income_type]
    return None


def build_document_checklist(state: UnderwritingState) -> dict:
    application = state["application"]
    evidence = state.get("field_evidence", {})
    record_labels = {
        f"bank_record:{record['record_id']}": RECORD_TYPE_LABELS[record["record_type"]]
        for record in state.get("bank_records", [])
    }
    income_type = application.get("income_source_type")
    required = [
        name for name in required_fields_for_application(application)
        if name in APPLICATION_FIELDS
    ]

    requests: dict[str, DocumentRequest] = {}
    on_file: list[OnFileItem] = []
    has_conflict = False
    for field_name in required:
        item = evidence.get(field_name)
        status = item["verification_status"] if item else "unverified"
        if status == "conflicting":
            has_conflict = True
        if status == "verified":
            source_label = next(
                (record_labels[i] for i in item["evidence_ids"] if i in record_labels),
                "本行紀錄",
            )
            on_file.append({"field_name": field_name, "source_label": source_label})
            continue
        document = document_for(field_name, income_type)
        if document is None:
            continue
        request = requests.setdefault(
            document, {"document": document, "fields": [], "reason": ""}
        )
        request["fields"].append(field_name)
        reason = _REASONS[status]
        if reason not in request["reason"].split("；"):
            request["reason"] = "；".join(filter(None, [request["reason"], reason]))

    notices = [CREDIT_CHECK_NOTICE]
    if has_conflict:
        notices.append(CONFLICT_NOTICE)

    assessment = dict(state.get("assessment", {}))
    assessment.update(
        {
            "document_requests": list(requests.values()),
            "already_on_file": on_file,
            "applicant_notices": notices,
            "verification_issues": list(
                state.get("verification", {}).get("issues", [])
            ),
        }
    )
    return {"assessment": assessment}
