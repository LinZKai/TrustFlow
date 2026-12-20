import os
from dataclasses import dataclass

from langchain_openai import ChatOpenAI

from trust_agent.answer_normalizers import LLMAnswerNormalizer
from trust_agent.conversation import LLMConversationExtractor
from trust_agent.follow_up import LLMFollowUpInterviewer


@dataclass(frozen=True)
class ModelSettings:
    """模型連線與結構化輸出設定。"""

    api_key: str
    model_name: str
    base_url: str | None = None
    structured_output_method: str = "function_calling"

    @classmethod
    def from_environment(cls) -> "ModelSettings":
        api_key = os.getenv("MODEL_API_KEY")
        model_name = os.getenv("MODEL_NAME")

        missing = [
            name
            for name, value in {
                "MODEL_API_KEY": api_key,
                "MODEL_NAME": model_name,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError(f"缺少模型環境變數：{', '.join(missing)}")

        return cls(
            api_key=api_key,
            model_name=model_name,
            base_url=os.getenv("MODEL_BASE_URL") or None,
            structured_output_method=os.getenv(
                "MODEL_STRUCTURED_OUTPUT_METHOD",
                "function_calling",
            ),
        )


def create_chat_model(
    settings: ModelSettings | None = None,
) -> ChatOpenAI:
    """建立共用的 OpenAI API 相容聊天模型。"""

    resolved_settings = settings or ModelSettings.from_environment()
    return ChatOpenAI(
        model=resolved_settings.model_name,
        api_key=resolved_settings.api_key,
        base_url=resolved_settings.base_url,
        temperature=0,
        max_retries=2,
    )


def create_llm_answer_normalizer(
    settings: ModelSettings | None = None,
) -> LLMAnswerNormalizer:
    """建立使用 OpenAI API 規格的自然語言回答正規化器。"""

    resolved_settings = settings or ModelSettings.from_environment()
    model = create_chat_model(resolved_settings)
    return LLMAnswerNormalizer(
        model=model,
        structured_output_method=resolved_settings.structured_output_method,
    )


def create_llm_conversation_extractor(
    settings: ModelSettings | None = None,
) -> LLMConversationExtractor:
    """建立使用同一模型端點的多欄位對話萃取器。"""

    resolved_settings = settings or ModelSettings.from_environment()
    model = create_chat_model(resolved_settings)
    return LLMConversationExtractor(
        model=model,
        structured_output_method=resolved_settings.structured_output_method,
    )



def create_llm_follow_up_interviewer(
    settings: ModelSettings | None = None,
) -> LLMFollowUpInterviewer:
    """建立釐清追問元件；模型失敗時自動改用固定問題。"""

    resolved_settings = settings or ModelSettings.from_environment()
    model = create_chat_model(resolved_settings)
    return LLMFollowUpInterviewer(
        model=model,
        structured_output_method=resolved_settings.structured_output_method,
    )
