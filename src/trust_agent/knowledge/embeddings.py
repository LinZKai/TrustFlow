import math
import os
from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable


DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-2"
DEFAULT_EMBEDDING_DIMENSION = 768
DOCUMENT_TEMPLATE = "title: none | text: {text}"
QUERY_TEMPLATE = "task: search result | query: {query}"


@dataclass(frozen=True)
class EmbeddingSettings:
    """本機 embedding 模型的部署設定。"""

    model_id: str = DEFAULT_EMBEDDING_MODEL
    revision: str | None = None
    device: str | None = None
    batch_size: int = 4
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION

    @classmethod
    def from_environment(cls) -> "EmbeddingSettings":
        raw_batch_size = os.getenv("EMBEDDING_BATCH_SIZE", "4")
        try:
            batch_size = int(raw_batch_size)
        except ValueError as exc:
            raise RuntimeError("EMBEDDING_BATCH_SIZE 必須是整數") from exc
        if batch_size < 1:
            raise RuntimeError("EMBEDDING_BATCH_SIZE 必須大於 0")

        raw_device = os.getenv("EMBEDDING_DEVICE", "auto").strip()
        device = None if raw_device.lower() == "auto" else raw_device
        return cls(
            model_id=os.getenv(
                "EMBEDDING_MODEL_ID",
                DEFAULT_EMBEDDING_MODEL,
            ).strip(),
            revision=os.getenv("EMBEDDING_MODEL_REVISION") or None,
            device=device,
            batch_size=batch_size,
        )


@dataclass(frozen=True)
class EmbeddingModelInfo:
    """寫入知識庫時一併保存的模型身分。"""

    model_id: str
    revision: str
    dimension: int
    max_sequence_length: int


@runtime_checkable
class EmbeddingProvider(Protocol):
    """上層 ingestion 與 search 共用的 embedding 契約。"""

    @property
    def info(self) -> EmbeddingModelInfo: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...

    def count_document_tokens(self, text: str) -> int: ...


class LocalEmbeddingGemmaProvider:
    """在 TrustFlow 執行環境載入 EmbeddingGemma 2 的文字模型。"""

    def __init__(
        self,
        settings: EmbeddingSettings | None = None,
        *,
        model: Any | None = None,
        resolved_revision: str | None = None,
    ) -> None:
        self._settings = settings or EmbeddingSettings.from_environment()
        if not self._settings.model_id:
            raise ValueError("embedding model_id 不可為空白")

        if model is None:
            model, loaded_revision = self._load_model(self._settings)
        else:
            loaded_revision = (
                resolved_revision
                or self._settings.revision
                or "injected-test-model"
            )
        self._model = model

        dimension = int(model.get_embedding_dimension())
        if dimension != self._settings.expected_dimension:
            raise RuntimeError(
                "embedding 向量維度不符："
                f"預期 {self._settings.expected_dimension}，實際 {dimension}"
            )
        max_sequence_length = int(model.max_seq_length)
        if max_sequence_length < 1:
            raise RuntimeError("embedding 模型輸入長度上限無效")
        self._info = EmbeddingModelInfo(
            model_id=self._settings.model_id,
            revision=loaded_revision,
            dimension=dimension,
            max_sequence_length=max_sequence_length,
        )

    @staticmethod
    def _load_model(settings: EmbeddingSettings) -> tuple[Any, str]:
        try:
            from huggingface_hub import HfApi
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                '缺少本機 embedding 套件，請執行 pip install -e ".[rag]"'
            ) from exc

        revision = settings.revision
        if revision is None:
            revision = HfApi().model_info(settings.model_id).sha
        if not revision:
            raise RuntimeError("無法解析 embedding 模型版本")

        kwargs: dict[str, Any] = {
            "revision": revision,
            "config_kwargs": {
                "vision_config": None,
                "audio_config": None,
            },
            "model_kwargs": {"attn_implementation": "eager"},
        }
        if settings.device is not None:
            kwargs["device"] = settings.device
        model = SentenceTransformer(settings.model_id, **kwargs)
        return model, revision

    @property
    def info(self) -> EmbeddingModelInfo:
        return self._info

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        prepared = self._validate_texts(texts, field_name="documents")
        inputs = [DOCUMENT_TEMPLATE.format(text=text) for text in prepared]
        return self._encode(inputs)

    def embed_query(self, query: str) -> list[float]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 不可為空白")
        inputs = [QUERY_TEMPLATE.format(query=query.strip())]
        return self._encode(inputs)[0]

    def count_document_tokens(self, text: str) -> int:
        prepared = self._validate_texts([text], field_name="documents")[0]
        value = DOCUMENT_TEMPLATE.format(text=prepared)
        return self._count_tokens(value)

    @staticmethod
    def _validate_texts(
        texts: Sequence[str],
        *,
        field_name: str,
    ) -> list[str]:
        if not texts:
            raise ValueError(f"{field_name} 不可為空")
        prepared: list[str] = []
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{field_name}[{index}] 不可為空白")
            prepared.append(text.strip())
        return prepared

    def _encode(self, inputs: Sequence[str]) -> list[list[float]]:
        too_long = [
            index
            for index, value in enumerate(inputs)
            if self._count_tokens(value) > self.info.max_sequence_length
        ]
        if too_long:
            raise ValueError(
                "embedding 輸入超過模型長度上限，索引位置："
                + ", ".join(str(index) for index in too_long)
            )
        raw_vectors = self._model.encode(
            list(inputs),
            prompt="",
            batch_size=self._settings.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = raw_vectors.tolist()
        if len(vectors) != len(inputs):
            raise RuntimeError("embedding 回傳數量與輸入數量不符")
        for vector in vectors:
            if len(vector) != self.info.dimension:
                raise RuntimeError("embedding 回傳維度不符")
            if not all(math.isfinite(float(value)) for value in vector):
                raise RuntimeError("embedding 含有 NaN 或無限值")
        return [[float(value) for value in vector] for vector in vectors]

    def _count_tokens(self, text: str) -> int:
        tokenized = self._model.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )
        return len(tokenized["input_ids"])
