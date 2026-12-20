from typing import Literal, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field, model_validator

from trust_agent.intake import (
    FIELD_QUESTIONS,
    FIELD_VALUE_GUIDANCE,
    normalize_answer,
)
from trust_agent.state import ApplicationField


class AnswerNormalizationError(RuntimeError):
    """模型服務無法完成回答正規化時的產品層例外。"""


class AnswerNormalizer(Protocol):
    """將使用者原始回答轉換成申請欄位值的介面。"""

    def normalize(
        self,
        field_name: ApplicationField,
        raw_answer: str,
    ) -> str | int: ...


class StrictAnswerNormalizer:
    """只接受目前欄位規格明確支援的輸入格式。"""

    def normalize(
        self,
        field_name: ApplicationField,
        raw_answer: str,
    ) -> str | int:
        return normalize_answer(field_name, raw_answer)


class AnswerExtraction(BaseModel):
    """模型對單一申請欄位回答的結構化理解結果。"""

    status: Literal["accepted", "needs_clarification"] = Field(
        description="回答可明確正規化時為 accepted，否則為 needs_clarification。"
    )
    normalized_text: str | None = Field(
        description="正規化後的純文字；數字欄位只保留十進位整數。"
    )
    reason: str | None = Field(
        description="需要進一步釐清時，提供簡短且可直接呈現給使用者的原因。"
    )

    @model_validator(mode="after")
    def validate_status_fields(self) -> "AnswerExtraction":
        if self.status == "accepted" and not self.normalized_text:
            raise ValueError("accepted 狀態必須包含 normalized_text")
        if self.status == "needs_clarification" and not self.reason:
            raise ValueError("needs_clarification 狀態必須包含 reason")
        return self


SYSTEM_PROMPT = """你是線上預審系統的資料正規化元件。
你只負責理解目前正在詢問的單一欄位，不進行授信判斷，也不補充使用者沒有提供的事實。

規則：
1. 回答足以得到單一明確值時，status 設為 accepted。
2. 回答模糊、包含多個可能值或與問題無關時，status 設為 needs_clarification。
3. 金額、月數與期數統一輸出十進位整數字串，不包含逗號、貨幣符號或單位。
4. K、W、萬、年等口語單位應轉換。例如 34K、3w4、3萬4 都是 34000；兩年為 24 個月。
5. 不得根據常識猜測缺少的數值。
6. reason 必須簡短、具體，並說明還需要使用者釐清什麼。
"""


class LLMAnswerNormalizer:
    """使用結構化模型輸出理解自然語言，再交由確定性規則驗證。"""

    def __init__(
        self,
        model: BaseChatModel,
        structured_output_method: str = "function_calling",
    ) -> None:
        self._structured_model = model.with_structured_output(
            AnswerExtraction,
            method=structured_output_method,
        )

    def normalize(
        self,
        field_name: ApplicationField,
        raw_answer: str,
    ) -> str | int:
        try:
            extraction = self._structured_model.invoke(
                [
                    ("system", SYSTEM_PROMPT),
                    (
                        "human",
                        "\n".join(
                            [
                                f"欄位名稱：{field_name}",
                                f"系統問題：{FIELD_QUESTIONS[field_name]}",
                                f"欄位規格：{FIELD_VALUE_GUIDANCE.get(field_name, '依系統問題正規化單一明確值')}",
                                f"使用者原始回答：{raw_answer}",
                            ]
                        ),
                    ),
                ]
            )
            if not isinstance(extraction, AnswerExtraction):
                raise TypeError(
                    "模型未回傳有效的 AnswerExtraction 結果"
                )
        except Exception as exc:
            # 供應商 SDK、網路與結構化輸出解析可能拋出不同例外。
            # 在這個整合邊界統一轉成產品層例外，避免 Workflow 綁定特定 SDK。
            raise AnswerNormalizationError(
                "模型服務暫時無法處理回答，請確認連線或服務狀態後重試"
            ) from exc

        if extraction.status == "needs_clarification":
            raise ValueError(extraction.reason or "需要進一步釐清回答")

        return normalize_answer(field_name, extraction.normalized_text)

