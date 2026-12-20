from typing import Any

import pytest

from trust_agent.knowledge.embeddings import (
    DOCUMENT_TEMPLATE,
    QUERY_TEMPLATE,
    EmbeddingSettings,
    LocalEmbeddingGemmaProvider,
)


class FakeVectors:
    def __init__(self, values: list[list[float]]) -> None:
        self._values = values

    def tolist(self) -> list[list[float]]:
        return self._values


class FakeEmbeddingModel:
    def __init__(self, dimension: int = 2) -> None:
        self.dimension = dimension
        self.max_seq_length = 128
        self.calls: list[dict[str, Any]] = []

    def get_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, inputs: list[str], **kwargs: Any) -> FakeVectors:
        self.calls.append({"inputs": inputs, **kwargs})
        return FakeVectors([[0.6, 0.8] for _ in inputs])

    def tokenizer(
        self,
        text: str,
        **_: Any,
    ) -> dict[str, list[int]]:
        return {"input_ids": list(range(max(1, len(text) // 2)))}


def _provider(model: FakeEmbeddingModel | None = None) -> LocalEmbeddingGemmaProvider:
    return LocalEmbeddingGemmaProvider(
        EmbeddingSettings(expected_dimension=2, batch_size=3),
        model=model or FakeEmbeddingModel(),
        resolved_revision="test-revision",
    )


def test_embedding_settings_load_defaults(monkeypatch) -> None:
    for name in (
        "EMBEDDING_MODEL_ID",
        "EMBEDDING_MODEL_REVISION",
        "EMBEDDING_DEVICE",
        "EMBEDDING_BATCH_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = EmbeddingSettings.from_environment()

    assert settings.model_id == "google/embeddinggemma-2"
    assert settings.revision is None
    assert settings.device is None
    assert settings.batch_size == 4


@pytest.mark.parametrize("value", ["zero", "0", "-1"])
def test_embedding_settings_reject_invalid_batch_size(
    monkeypatch,
    value: str,
) -> None:
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", value)

    with pytest.raises(RuntimeError, match="EMBEDDING_BATCH_SIZE"):
        EmbeddingSettings.from_environment()


def test_provider_uses_distinct_document_and_query_templates() -> None:
    model = FakeEmbeddingModel()
    provider = _provider(model)

    documents = provider.embed_documents(["第一條內容", "第二條內容"])
    query = provider.embed_query("申請需要哪些資料？")

    assert documents == [[0.6, 0.8], [0.6, 0.8]]
    assert query == [0.6, 0.8]
    assert model.calls[0]["inputs"] == [
        DOCUMENT_TEMPLATE.format(text="第一條內容"),
        DOCUMENT_TEMPLATE.format(text="第二條內容"),
    ]
    assert model.calls[1]["inputs"] == [
        QUERY_TEMPLATE.format(query="申請需要哪些資料？")
    ]
    assert model.calls[0]["normalize_embeddings"] is True
    assert provider.info.revision == "test-revision"
    assert provider.info.max_sequence_length == 128
    assert provider.count_document_tokens("第一條內容") > 0


def test_provider_rejects_wrong_model_dimension() -> None:
    with pytest.raises(RuntimeError, match="向量維度不符"):
        _provider(FakeEmbeddingModel(dimension=3))


@pytest.mark.parametrize("value", ["", "   "])
def test_provider_rejects_empty_query(value: str) -> None:
    with pytest.raises(ValueError, match="query 不可為空白"):
        _provider().embed_query(value)
