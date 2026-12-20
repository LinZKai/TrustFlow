"""申請人看到的申請進度：整個信貸流程的步驟，以及目前在哪一步。

本系統只負責第一步（線上申請與預審），送出後交給審核人員；之後的步驟由
銀行其他流程處理，這裡只說明會發生什麼，不承諾時程，也不透露審核結果。
步驟文字由程式固定提供，Agent 只轉述，不自行編寫流程。
"""

from dataclasses import dataclass
from typing import Literal

from trust_agent.contracts import WorkflowStatus


StepState = Literal["done", "current", "upcoming"]


@dataclass(frozen=True)
class ProgressStep:
    code: str
    title: str
    description: str
    state: StepState


# (code, title, description)；順序即流程順序。
APPLICATION_STEPS: tuple[tuple[str, str, str], ...] = (
    (
        "online_application",
        "線上申請",
        "在這段對話中提供申請資料、確認內容並送出。",
    ),
    (
        "reviewer_contact",
        "審核人員聯繫與補件",
        "審核人員會與您聯繫，確認申請資料，並請您提供需要準備的文件。",
    ),
    (
        "credit_review",
        "審核",
        "銀行查詢信用紀錄並審核申請。",
    ),
    (
        "decision_notice",
        "通知審核結果與貸款條件",
        "審核完成後，銀行會通知您結果；核准時會說明核貸金額、利率、期數與相關費用。",
    ),
    (
        "contract",
        "審閱契約與簽約",
        "簽約前您有時間審閱契約條款，確認後再簽約。",
    ),
    (
        "disbursement",
        "撥款",
        "完成簽約後，款項撥入您指定的帳戶。",
    ),
)

# 本系統只知道案件是否已送出；送出後的進度由銀行其他流程掌握，
# 所以送出後一律停在「審核人員聯繫與補件」，不推測後續步驟是否完成。
_CURRENT_STEP: dict[WorkflowStatus, int] = {
    "awaiting_applicant_input": 0,
    "awaiting_system_retry": 0,
    "awaiting_human_review": 1,
    "completed": 1,
}


def application_progress(status: WorkflowStatus) -> list[ProgressStep]:
    current = _CURRENT_STEP[status]
    return [
        ProgressStep(
            code=code,
            title=title,
            description=description,
            state=(
                "done" if index < current else "current" if index == current else "upcoming"
            ),
        )
        for index, (code, title, description) in enumerate(APPLICATION_STEPS)
    ]


def contact_note(application_id: str, status: WorkflowStatus) -> str | None:
    """送出後告訴申請人怎麼查詢與聯繫；送出前不需要。"""

    if _CURRENT_STEP[status] == 0:
        return None
    return (
        "審核人員會主動與您聯繫。之後想查詢進度，可以隨時在這裡詢問；"
        f"與審核人員聯繫時，請提供案件編號 {application_id}。"
    )
