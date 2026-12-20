import pytest

from trust_agent.model import ModelSettings


def test_model_settings_reports_missing_required_environment(monkeypatch) -> None:
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)

    with pytest.raises(
        RuntimeError,
        match="MODEL_API_KEY, MODEL_NAME",
    ):
        ModelSettings.from_environment()


def test_model_settings_loads_openai_compatible_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "test-key")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setenv("MODEL_BASE_URL", "https://models.example/v1")
    monkeypatch.setenv("MODEL_STRUCTURED_OUTPUT_METHOD", "json_schema")

    settings = ModelSettings.from_environment()

    assert settings.api_key == "test-key"
    assert settings.model_name == "test-model"
    assert settings.base_url == "https://models.example/v1"
    assert settings.structured_output_method == "json_schema"
