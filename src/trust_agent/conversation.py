from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field

from trust_agent.intake import FIELD_LABELS, normalize_answer
from trust_agent.state import (
    ApplicationField,
    CandidateFieldUpdate,
    QuestionDefinition,
)


class ConversationExtractionError(RuntimeError):
    """模型服務無法完成對話欄位萃取時的產品層例外。"""


class ExtractedApplicationField(BaseModel):
    """模型從對話中辨識出的單一申請欄位。"""

    field_name: ApplicationField = Field(
        description="對應的申請欄位名稱。"
    )
    normalized_text: str = Field(
        description="正規化後的欄位值；數字只保留十進位整數。"
    )
    source_quote: str = Field(
        description="支持此欄位值的最短使用者原文。"
    )


class UnresolvedNote(BaseModel):
    """使用者有提到、但無法得到單一明確值的內容。"""

    field_name: ApplicationField | None = Field(
        description="需要釐清的申請欄位；與任何欄位無關時為 null。"
    )
    reason: str = Field(
        description="直接對申請人說的簡短說明，指出還需要補充什麼；不寫欄位英文名稱，也不稱對方為「使用者」。"
    )


class ConversationExtraction(BaseModel):
    """一段對話中可安全提出的候選申請資料。"""

    fields: list[ExtractedApplicationField] = Field(default_factory=list)
    unresolved_notes: list[UnresolvedNote] = Field(
        default_factory=list,
        description="使用者有提到但模糊或矛盾、需要後續釐清的內容。",
    )


@dataclass(frozen=True)
class ConversationExtractionResult:
    """通過 Python 欄位規格驗證後的萃取結果。"""

    updates: list[CandidateFieldUpdate]
    warnings: list[str]
    # 與 warnings 依序對應的欄位；None 或缺少代表與特定欄位無關。
    warning_fields: list[ApplicationField | None] = field(default_factory=list)


class ConversationExtractor(Protocol):
    """從使用者對話提出候選申請欄位的介面。"""

    def extract(
        self,
        message: str,
        turn_id: str,
        question: QuestionDefinition | None = None,
        *,
        clarification_notes: list[str] | None = None,
    ) -> ConversationExtractionResult: ...


CONVERSATION_EXTRACTION_PROMPT = """你是線上預審系統的申請資料萃取元件。
你只從目前這一段使用者訊息擷取明確說出的申請資料，不進行授信判斷，
也不得使用常識補充使用者沒有提供的資訊。

可用欄位：requested_amount、term_months、loan_purpose、
income_source_type、employment_tenure_months、monthly_income、
monthly_debt_payment、employer_name、business_scope、
business_operating_months、income_source_description。

規則：
1. 只輸出使用者本次訊息明確提供的欄位。
2. 數字欄位轉成十進位整數字串；兩年等於 24 個月。
3. income_source_type 只能是 salaried、self_employed、freelance、
   pension、other 之一。
4. source_quote 保留支持該值的最短原文，不得改寫成新事實。
5. 使用者有提到、但模糊、矛盾或無法得到單一值的內容不要放入 fields，改放 unresolved_notes，並標明對應的 field_name。
6. 若系統剛詢問明確欄位，簡短回答可以依該問題解讀；否則有單位的欄位若只出現數字，必須要求釐清單位。
7. 不要因為出現薪資、公司名稱或「其他都正確」就重新推測收入類型；只輸出本次明確陳述或修改的事實。
8. 收入來源的條件補充欄位只有在本次訊息明確提供時才輸出：
   - salaried：任職單位輸出為 employer_name。
   - self_employed：經營內容輸出為 business_scope，經營期間輸出為 business_operating_months。
   - freelance、pension、other：具體收入來源輸出為 income_source_description。
9. 同一段使用者原文可以同時支持收入來源類型與其補充欄位。例如「主要收入是勞保退休金」可同時輸出 income_source_type=pension 與 income_source_description=勞保退休金；兩個欄位可以使用相同的 source_quote。
10. 使用者沒有提到的欄位不是待釐清事項，不要放入 unresolved_notes；缺漏欄位由系統另外逐一詢問。
11. 若系統剛詢問明確欄位，回答必須輸出到該欄位；同一段原文若也支持其他欄位可一併輸出（例如系統詢問工作年資，自營業者回答「這家店做三年了」，employment_tenure_months 與 business_operating_months 都輸出 36）。
12. 若系統剛請使用者釐清某些事項，而本次訊息沒有提供新的明確值（例如只表示沒有要更改），fields 與 unresolved_notes 都留空，不要重複提出相同的事項。
"""


class LLMConversationExtractor:
    """使用結構化模型輸出萃取多個欄位，再由 Python 驗證。"""

    def __init__(
        self,
        model: BaseChatModel,
        structured_output_method: str = "function_calling",
    ) -> None:
        self._structured_model = model.with_structured_output(
            ConversationExtraction,
            method=structured_output_method,
        )

    def extract(
        self,
        message: str,
        turn_id: str,
        question: QuestionDefinition | None = None,
        *,
        clarification_notes: list[str] | None = None,
    ) -> ConversationExtractionResult:
        context_lines = []
        if question is not None:
            context_lines = [
                f"系統剛詢問的欄位：{question['target_field']}",
                f"系統問題：{question['question']}",
            ]
        if clarification_notes:
            context_lines.append(
                "系統剛請使用者釐清：" + "；".join(clarification_notes)
            )
        try:
            extraction = self._structured_model.invoke(
                [
                    ("system", CONVERSATION_EXTRACTION_PROMPT),
                    (
                        "human",
                        "\n".join(
                            [
                                *context_lines,
                                f"使用者訊息：{message}",
                            ]
                        ),
                    ),
                ]
            )
            if not isinstance(extraction, ConversationExtraction):
                raise TypeError(
                    "模型未回傳有效的 ConversationExtraction 結果"
                )
        except Exception as exc:
            raise ConversationExtractionError(
                "模型服務暫時無法整理申請內容，請確認連線或服務狀態後重試"
            ) from exc

        updates: list[CandidateFieldUpdate] = []
        # 顯示文字由 Python 組成：中文欄位名稱 + 模型的說明。
        warnings = [
            f"{FIELD_LABELS[note.field_name]}：{note.reason}" if note.field_name else note.reason
            for note in extraction.unresolved_notes
        ]
        warning_fields: list[ApplicationField | None] = [
            note.field_name for note in extraction.unresolved_notes
        ]
        seen_fields: set[ApplicationField] = set()

        for extracted_field in extraction.fields:
            field_name = extracted_field.field_name
            if field_name in seen_fields:
                warnings.append(f"{FIELD_LABELS[field_name]}：您提到了不只一個數值，請確認是哪一個。")
                warning_fields.append(field_name)
                continue

            try:
                value = normalize_answer(
                    field_name,
                    extracted_field.normalized_text,
                )
            except ValueError as exc:
                warnings.append(f"{FIELD_LABELS[field_name]}：{exc}")
                warning_fields.append(field_name)
                continue

            seen_fields.add(field_name)
            updates.append(
                {
                    "field_name": field_name,
                    "value": value,
                    "source_quote": extracted_field.source_quote,
                    "turn_id": turn_id,
                }
            )

        return ConversationExtractionResult(
            updates=updates,
            warnings=warnings,
            warning_fields=warning_fields,
        )
