from trust_agent.evidence import DATA_READINESS_LABELS
from trust_agent.intake import FIELD_LABELS

_PRIORITY_LABELS = {
    "fast_track": "快速通道（資料已由本行紀錄確認，確認摘要後即可簽核）",
    "standard": "一般",
    "attention": "優先處理（有待釐清事項或需人工判斷）",
}

ISSUE_LABELS = {
    "income_mismatch": "月收入與本行紀錄不一致",
    "employer_changed": "任職單位與薪轉紀錄不同",
    "record_stale": "本行收入紀錄已過期",
    "debt_understated": "陳述債務低於本行貸款月付",
    "income_type_mismatch": "收入類型與本行紀錄不同",
}
from trust_agent.state import UnderwritingState


def render_report(state: UnderwritingState) -> dict:
    """根據結構化評估產生審查報告。"""

    assessment = dict(state["assessment"])
    lines = [
        "AI 初步預審報告",
        "",
        f"案件編號：{state['application_id']}",
        f"初步建議：{assessment['recommendation']}",
        f"審核分流：{_PRIORITY_LABELS.get(assessment.get('review_priority'), '未分流')}",
        f"資料驗證狀態：{DATA_READINESS_LABELS[assessment['data_readiness']]}",
    ]
    fields_requiring_verification = assessment[
        "fields_requiring_verification"
    ]
    if fields_requiring_verification:
        labels = [
            FIELD_LABELS[field_name]
            for field_name in fields_requiring_verification
        ]
        lines.extend(["", "待驗證資料：", f"- {'、'.join(labels)}"])
    priority_reasons = assessment.get("priority_reasons", [])
    if priority_reasons:
        lines.extend(["", "分流原因：", *[f"- {item}" for item in priority_reasons]])
    on_file = assessment.get("already_on_file", [])
    if on_file:
        lines.extend(["", "已由本行紀錄確認："])
        lines.extend(
            f"- {FIELD_LABELS[item['field_name']]}（{item['source_label']}）"
            for item in on_file
        )
    issues = assessment.get("verification_issues", [])
    if issues:
        lines.extend(["", "待釐清事項："])
        for issue in issues:
            lines.append(f"- {ISSUE_LABELS[issue['code']]}：{issue['reviewer_detail']}")
            for exchange in issue["exchanges"]:
                lines.append(f"  問：{exchange['question']}")
                lines.append(f"  答：{exchange['answer']}")
            if issue["applicant_note"]:
                lines.append(f"  整理：{issue['applicant_note']}")
            if issue["resolution"] == "reviewer":
                lines.append("  未在對話中追問，請審核人員判斷")
    documents = assessment.get("document_requests", [])
    if documents:
        lines.extend(["", "已提醒申請人準備："])
        lines.extend(
            f"- {item['document']}（{item['reason']}）" for item in documents
        )
    findings = assessment["rule_findings"]
    if findings:
        lines.extend(["", "判斷依據：", *[f"- {item}" for item in findings]])
    lines.extend(
        [
            "",
            "規則預審結果與資料驗證狀態相互獨立；通過規則不代表資料已完成驗證。",
            "本報告為 AI 初步預審結果，正式決定由授權審查人員覆核。",
        ]
    )
    assessment["report_text"] = "\n".join(lines)
    return {
        "assessment": assessment,
        "case_stage": "awaiting_human_review",
    }
