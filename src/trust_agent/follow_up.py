"""釐清追問：規則決定「追問什麼」，LLM 決定「怎麼問、是否再問一句」。

邊界由 Python 保證，而不是只靠 prompt：
- 主題只來自 ISSUE_DEFINITIONS，模型不能自己開新話題。
- 模型只拿到中性主題與申請人自己的回答，看不到本行紀錄數值，無從透露。
- 每件事最多追問 MAX_QUESTIONS_PER_ISSUE 次，之後一律結束並交給審核人員。
- 模型失敗或輸出不合格時改用固定問題，追問永遠不會卡住流程。
- 申請人的說明只存成補充說明，不改寫申請欄位，也不影響預審規則。
"""

from dataclasses import dataclass
from typing import Literal, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from trust_agent.intake import FIELD_LABELS
from trust_agent.state import ApplicationValue, VerificationIssue
from trust_agent.verification import ISSUE_DEFINITIONS


MAX_QUESTIONS_PER_ISSUE = 2
MAX_QUESTION_LENGTH = 120


@dataclass(frozen=True)
class FollowUpDecision:
    """下一步：提出 question，或以 applicant_note 結束這件事。"""

    question: str | None = None
    applicant_note: str | None = None


class FollowUpInterviewer(Protocol):
    def next_turn(
        self,
        issue: VerificationIssue,
        declared_value: ApplicationValue | None,
        can_ask: bool,
    ) -> FollowUpDecision: ...


class FixedFollowUpInterviewer:
    """不使用模型：每件事問一次固定問題，回答原文作為補充說明。"""

    def next_turn(
        self,
        issue: VerificationIssue,
        declared_value: ApplicationValue | None,
        can_ask: bool,
    ) -> FollowUpDecision:
        if not issue["exchanges"] and can_ask:
            return FollowUpDecision(
                question=ISSUE_DEFINITIONS[issue["code"]]["fallback_question"]
            )
        return FollowUpDecision(applicant_note=summarize_answers(issue))


def summarize_answers(issue: VerificationIssue) -> str:
    answers = [exchange["answer"] for exchange in issue["exchanges"]]
    return "申請人說明：" + "／".join(answers) if answers else "申請人未說明"


class FollowUpTurn(BaseModel):
    action: Literal["ask", "conclude"] = Field(
        description="還需要申請人說明時為 ask；已說明清楚或申請人不願說明時為 conclude。"
    )
    question: str | None = Field(
        default=None,
        description="action 為 ask 時，下一個要問申請人的單一問題。",
    )
    reviewer_note: str | None = Field(
        default=None,
        description="action 為 conclude 時，客觀整理申請人說明的一到兩句話。",
    )


FOLLOW_UP_PROMPT = """你是銀行線上信貸預審的釐清追問元件。
系統已用固定規則找出一件需要申請人說明的事項；你只負責決定下一句怎麼問，
或結束追問並替審核人員整理申請人的說明。

規則：
1. 只能詢問「待釐清事項」本身，不得延伸到健康、家庭、宗教、政治或其他無關話題。
2. 一次只問一個問題，使用繁體中文，口語、有禮貌，60 字以內。
3. 用中性說法，不要指控或暗示申請人說謊，也不要說出「不一致」「矛盾」等字眼。
   也不得提到本行紀錄、入帳紀錄或任何比對結果，不說資料有「差異」「落差」「出入」。
4. 需要申請人重新確認數字時，請對方自己說出金額；不要把申請人提供的值放進問題，
   讓對方只需回答「對」或「是」（例如不要問「是 12,000 元對嗎？」）。
5. 不得評論是否會核准、利率、額度或審核結果。
6. 你不知道本行紀錄的實際內容，不得猜測或編造任何金額、公司名稱或日期。
7. 已有回答時：回答已說明原因，或申請人表示不清楚、不願說明，就 conclude；
   只有回答與問題無關或明顯不完整時才再問一次。
8. 「是否還能追問」為否時，必須 conclude。
9. conclude 時 reviewer_note 用一到兩句客觀整理申請人說了什麼，不加入你的判斷。
"""


class LLMFollowUpInterviewer:
    def __init__(
        self,
        model: BaseChatModel,
        structured_output_method: str = "function_calling",
        fallback: FollowUpInterviewer | None = None,
    ) -> None:
        self._structured_model = model.with_structured_output(
            FollowUpTurn,
            method=structured_output_method,
        )
        self._fallback = fallback or FixedFollowUpInterviewer()

    def next_turn(
        self,
        issue: VerificationIssue,
        declared_value: ApplicationValue | None,
        can_ask: bool,
    ) -> FollowUpDecision:
        history = [
            f"第 {index} 問：{exchange['question']}\n申請人回答：{exchange['answer']}"
            for index, exchange in enumerate(issue["exchanges"], start=1)
        ]
        try:
            turn = self._structured_model.invoke(
                [
                    ("system", FOLLOW_UP_PROMPT),
                    (
                        "human",
                        "\n".join(
                            [
                                f"待釐清事項：{ISSUE_DEFINITIONS[issue['code']]['applicant_topic']}",
                                f"相關欄位：{FIELD_LABELS[issue['field_name']]}",
                                f"申請人提供的值：{declared_value}",
                                "問答紀錄：" + ("\n" + "\n".join(history) if history else "（尚未詢問）"),
                                f"是否還能追問：{'是' if can_ask else '否'}",
                            ]
                        ),
                    ),
                ]
            )
            if not isinstance(turn, FollowUpTurn):
                raise TypeError("模型未回傳有效的 FollowUpTurn")
        except Exception:
            # 追問是輔助功能：模型不可用時改用固定問題，不讓申請卡住。
            return self._fallback.next_turn(issue, declared_value, can_ask)

        question = (turn.question or "").strip()
        if turn.action == "ask" and can_ask and 0 < len(question) <= MAX_QUESTION_LENGTH:
            return FollowUpDecision(question=question)
        if turn.action == "conclude" and issue["exchanges"]:
            note = (turn.reviewer_note or "").strip()
            # 保留原文，審核人員不必只依賴模型的整理。
            return FollowUpDecision(
                applicant_note=f"{note}（{summarize_answers(issue)}）"
                if note
                else summarize_answers(issue)
            )
        return self._fallback.next_turn(issue, declared_value, can_ask)
