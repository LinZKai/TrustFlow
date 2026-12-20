"""申請資料與本行紀錄的比對規則。

規則刻意寫成彼此獨立的檢查，而不是分支樹：每條只回答「這個案件有沒有某個
需要處理的狀況」，命中就產生一件待釐清事項。新增規則不必考慮與其他規則的組合；
一個案件同時命中多條時，就是有多件事要處理。

比對結果只改變欄位的證據狀態，不改寫申請人陳述的值；不一致由審核人員判斷。
"""

from collections.abc import Callable, Sequence
from datetime import date
from typing import TypedDict

from trust_agent.intake import FIELD_LABELS
from trust_agent.state import (
    ApplicationData,
    ApplicationField,
    ApplicationValue,
    BankRecord,
    FieldEvidence,
    IssueCode,
    UnderwritingState,
    VerificationIssue,
)


STALE_AFTER_DAYS = 183
INCOME_TOLERANCE = 0.10
INCOME_RECORD_TYPES = frozenset({"payroll_deposit", "pension_deposit"})


class IssueDefinition(TypedDict):
    resolution: str
    # 給追問元件的主題：只寫「想了解什麼」，不含紀錄數值，也不描述比對結果；
    # 模型無從透露它不知道的資料，申請人也不會因得知比對結果而調整說法。
    applicant_topic: str
    fallback_question: str


ISSUE_DEFINITIONS: dict[IssueCode, IssueDefinition] = {
    "income_mismatch": {
        "resolution": "follow_up",
        "applicant_topic": (
            "想了解申請人月收入的組成，例如本薪以外是否有兼職、獎金、加班費，"
            "或近期是否調薪"
        ),
        "fallback_question": (
            "為了讓審核更順利，想跟您確認：您提供的月收入是否包含兼職、獎金或近期調薪等"
            "其他收入？"
        ),
    },
    "employer_changed": {
        "resolution": "follow_up",
        "applicant_topic": (
            "想確認申請人目前的工作是否最近才更換，以及到職多久"
        ),
        "fallback_question": "請問您最近是否有更換工作？目前這份工作到職多久了？",
    },
    "record_stale": {
        "resolution": "follow_up",
        "applicant_topic": (
            "想了解申請人目前的薪資或退休金匯入哪個帳戶，以及最近工作或入帳帳戶"
            "是否有變動"
        ),
        "fallback_question": (
            "請問您目前的薪資或收入是匯入哪家銀行的帳戶？最近工作或入帳帳戶是否有變動？"
        ),
    },
    "debt_understated": {
        "resolution": "follow_up",
        "applicant_topic": (
            "想請申請人確認所有貸款與信用卡（包含本行與他行）的每月還款總額"
        ),
        "fallback_question": (
            "想再跟您確認一下：包含本行與他行的貸款和信用卡，您每月的還款總額大約是多少？"
        ),
    },
    "income_type_mismatch": {
        # 收入類型與紀錄不同需要專業判斷，不在對話中追問。
        "resolution": "reviewer",
        "applicant_topic": "想了解申請人主要收入的類型",
        "fallback_question": "",
    },
}


def reconcile_bank_records(
    application: ApplicationData,
    field_evidence: dict[ApplicationField, FieldEvidence],
    bank_records: Sequence[BankRecord],
    as_of: date,
) -> tuple[dict[ApplicationField, FieldEvidence], list[VerificationIssue]]:
    """比對申請資料與本行紀錄，回傳更新後的證據狀態與待釐清事項。"""

    evidence = {name: dict(item) for name, item in field_evidence.items()}
    issues: list[VerificationIssue] = []

    income_record = _latest(
        record for record in bank_records
        if record["record_type"] in INCOME_RECORD_TYPES
    )
    if income_record is not None:
        observed = date.fromisoformat(income_record["observed_at"])
        stale = (as_of - observed).days > STALE_AFTER_DAYS
        declared_fields = [
            field_name
            for field_name in income_record["facts"]
            if _has_value(application.get(field_name))
        ]
        if stale:
            for field_name in declared_fields:
                evidence[field_name] = _evidence(
                    evidence, field_name, income_record, "stale"
                )
            issues.append(
                _issue(
                    "record_stale",
                    "monthly_income",
                    income_record,
                    f"最後一筆收入入帳紀錄為 {income_record['observed_at']}，"
                    f"已超過 {STALE_AFTER_DAYS} 天",
                )
            )
        else:
            for field_name in declared_fields:
                declared = application.get(field_name)
                recorded = income_record["facts"][field_name]
                matched = _MATCHERS.get(field_name, _same_text)(declared, recorded)
                evidence[field_name] = _evidence(
                    evidence,
                    field_name,
                    income_record,
                    "verified" if matched else "conflicting",
                    source="bank_record" if matched else "customer_declared",
                )
                if not matched and field_name in _MISMATCH_ISSUES:
                    issues.append(
                        _issue(
                            _MISMATCH_ISSUES[field_name],
                            field_name,
                            income_record,
                            f"申請人陳述{FIELD_LABELS[field_name]}：{_fmt(declared)}；"
                            f"本行紀錄（{income_record['observed_at']}）："
                            f"{_fmt(recorded)}",
                        )
                    )

    loans = [r for r in bank_records if r["record_type"] == "own_bank_loan"]
    declared_debt = application.get("monthly_debt_payment")
    if loans and isinstance(declared_debt, int):
        known_debt = sum(int(r["facts"].get("monthly_debt_payment", 0)) for r in loans)
        latest_loan = _latest(loans)
        assert latest_loan is not None
        if declared_debt < known_debt:
            evidence["monthly_debt_payment"] = _evidence(
                evidence, "monthly_debt_payment", latest_loan, "conflicting"
            )
            issues.append(
                _issue(
                    "debt_understated",
                    "monthly_debt_payment",
                    latest_loan,
                    f"申請人陳述每月債務 {declared_debt:,} 元，低於本行貸款月付 "
                    f"{known_debt:,} 元",
                )
            )
        else:
            # 本行貸款已涵蓋在陳述內；他行債務仍須經授權查詢聯徵。
            evidence["monthly_debt_payment"] = _evidence(
                evidence, "monthly_debt_payment", latest_loan, "pending_verification"
            )

    return evidence, issues


def create_reconcile_bank_records_node(today: Callable[[], date] = date.today):
    """建立比對節點；today 可注入，讓紀錄是否過期的判斷可測試。"""

    def reconcile_bank_records_node(state: UnderwritingState) -> dict:
        if "verification" in state:
            # 已比對過（例如節點重新執行）：保留既有追問紀錄。
            return {}
        evidence, issues = reconcile_bank_records(
            state["application"],
            state.get("field_evidence", {}),
            state.get("bank_records", []),
            today(),
        )
        return {
            "field_evidence": evidence,
            "verification": {
                "issues": issues,
                "pending_issue_index": None,
                "pending_question": None,
            },
        }

    return reconcile_bank_records_node


def _matches_income(declared: ApplicationValue | None, recorded: ApplicationValue) -> bool:
    if not isinstance(declared, int) or not isinstance(recorded, int) or recorded <= 0:
        return False
    return abs(declared - recorded) <= recorded * INCOME_TOLERANCE


def _matches_employer(declared: ApplicationValue | None, recorded: ApplicationValue) -> bool:
    a, b = _normalize_name(declared), _normalize_name(recorded)
    # 「信任科技」與「信任科技股份有限公司」視為相同。
    return bool(a and b) and (a in b or b in a)


def _same_text(declared: ApplicationValue | None, recorded: ApplicationValue) -> bool:
    return str(declared).strip() == str(recorded).strip()


_MATCHERS = {
    "monthly_income": _matches_income,
    "employer_name": _matches_employer,
}

_MISMATCH_ISSUES: dict[ApplicationField, IssueCode] = {
    "monthly_income": "income_mismatch",
    "employer_name": "employer_changed",
    "income_source_type": "income_type_mismatch",
}


def _normalize_name(value: ApplicationValue | None) -> str:
    text = str(value or "").strip()
    for suffix in ("股份有限公司", "有限公司", "公司"):
        text = text.removesuffix(suffix)
    return text.replace(" ", "")


def _latest(records) -> BankRecord | None:
    return max(records, key=lambda r: r["observed_at"], default=None)


def _has_value(value: ApplicationValue | None) -> bool:
    return value is not None and value != ""


def _fmt(value: ApplicationValue | None) -> str:
    return f"{value:,}" if isinstance(value, int) else str(value)


def _evidence(
    evidence: dict[ApplicationField, FieldEvidence],
    field_name: ApplicationField,
    record: BankRecord,
    status: str,
    source: str = "customer_declared",
) -> FieldEvidence:
    previous_ids = evidence.get(field_name, {}).get("evidence_ids", [])
    return {
        "source": source,
        "verification_status": status,
        "observed_at": record["observed_at"],
        "evidence_ids": [*previous_ids, f"bank_record:{record['record_id']}"],
    }


def _issue(
    code: IssueCode,
    field_name: ApplicationField,
    record: BankRecord,
    reviewer_detail: str,
) -> VerificationIssue:
    return {
        "code": code,
        "field_name": field_name,
        "record_id": record["record_id"],
        "reviewer_detail": reviewer_detail,
        "resolution": ISSUE_DEFINITIONS[code]["resolution"],
        "status": "open",
        "exchanges": [],
        "applicant_note": None,
    }
