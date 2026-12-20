from unittest.mock import Mock

import pytest

from trust_agent.answer_normalizers import (
    AnswerExtraction,
    AnswerNormalizationError,
    LLMAnswerNormalizer,
    StrictAnswerNormalizer,
)


def test_llm_normalizer_converts_natural_language_to_validated_integer() -> None:
    model = Mock()
    structured_model = Mock()
    model.with_structured_output.return_value = structured_model
    structured_model.invoke.return_value = AnswerExtraction(
        status="accepted",
        normalized_text="55000",
        reason=None,
    )

    normalizer = LLMAnswerNormalizer(model)
    result = normalizer.normalize("monthly_income", "底薪加津貼大約五萬五")

    assert result == 55_000
    model.with_structured_output.assert_called_once_with(
        AnswerExtraction,
        method="function_calling",
    )
    messages = structured_model.invoke.call_args.args[0]
    assert "monthly_income" in messages[1][1]
    assert "底薪加津貼大約五萬五" in messages[1][1]


def test_llm_normalizer_requests_clarification_for_ambiguous_answer() -> None:
    model = Mock()
    structured_model = Mock()
    model.with_structured_output.return_value = structured_model
    structured_model.invoke.return_value = AnswerExtraction(
        status="needs_clarification",
        normalized_text=None,
        reason="請確認平均月收入的明確金額",
    )

    normalizer = LLMAnswerNormalizer(model)

    with pytest.raises(ValueError, match="請確認平均月收入的明確金額"):
        normalizer.normalize("monthly_income", "不太一定")


def test_llm_normalizer_hides_provider_error_behind_product_error() -> None:
    model = Mock()
    structured_model = Mock()
    model.with_structured_output.return_value = structured_model
    structured_model.invoke.side_effect = RuntimeError(
        "Authorization: Bearer should-not-be-shown"
    )
    normalizer = LLMAnswerNormalizer(model)

    with pytest.raises(
        AnswerNormalizationError,
        match="模型服務暫時無法處理回答",
    ) as captured:
        normalizer.normalize("monthly_income", "大約八萬")

    assert "should-not-be-shown" not in str(captured.value)
    assert isinstance(captured.value.__cause__, RuntimeError)


def test_llm_normalizer_rejects_missing_structured_output() -> None:
    model = Mock()
    structured_model = Mock()
    model.with_structured_output.return_value = structured_model
    structured_model.invoke.return_value = None
    normalizer = LLMAnswerNormalizer(model)

    with pytest.raises(
        AnswerNormalizationError,
        match="模型服務暫時無法處理回答",
    ) as captured:
        normalizer.normalize("monthly_income", "大約八萬")

    assert isinstance(captured.value.__cause__, TypeError)


@pytest.mark.parametrize(
    ("raw_answer", "expected"),
    [
        ("固定受僱", "salaried"),
        ("自營業", "self_employed"),
        ("接案／佣金", "freelance"),
        ("退休金", "pension"),
        ("其他", "other"),
    ],
)
def test_strict_normalizer_maps_income_source_aliases(
    raw_answer: str,
    expected: str,
) -> None:
    normalizer = StrictAnswerNormalizer()

    assert normalizer.normalize("income_source_type", raw_answer) == expected

