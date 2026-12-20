from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse


REQUIRED_METADATA = {
    "document_id",
    "title",
    "issuer",
    "document_type",
    "version",
    "source_url",
    "retrieved_at",
    "status",
}
DOCUMENT_STATUSES = {"active", "superseded", "draft"}


@dataclass(frozen=True)
class KnowledgeDocument:
    document_id: str
    title: str
    issuer: str
    document_type: str
    version: str
    source_url: str
    retrieved_at: date
    status: str
    content: str
    content_hash: str
    effective_from: date | None = None
    effective_to: date | None = None
    metadata: dict[str, str] = field(default_factory=dict)


def load_markdown_document(path: Path) -> KnowledgeDocument:
    """讀取 TrustFlow 嚴格 front matter 與 Markdown 正文。"""

    raw = path.read_text(encoding="utf-8-sig")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    metadata, content = _split_front_matter(normalized, path)
    missing = sorted(REQUIRED_METADATA - metadata.keys())
    if missing:
        raise ValueError(f"缺少 metadata：{', '.join(missing)}")
    if not content.strip():
        raise ValueError("Markdown 正文不可為空")
    if not any(line.startswith("# ") for line in content.splitlines()):
        raise ValueError("Markdown 正文必須包含一個一級標題")

    status = metadata["status"]
    if status not in DOCUMENT_STATUSES:
        raise ValueError(
            "status 必須是 active、superseded 或 draft"
        )
    source = urlparse(metadata["source_url"])
    if source.scheme not in {"http", "https"} or not source.netloc:
        raise ValueError("source_url 必須是有效的 HTTP(S) 網址")

    effective_from = _optional_date(metadata, "effective_from")
    effective_to = _optional_date(metadata, "effective_to")
    if (
        effective_from is not None
        and effective_to is not None
        and effective_to < effective_from
    ):
        raise ValueError("effective_to 不可早於 effective_from")

    known_keys = REQUIRED_METADATA | {"effective_from", "effective_to"}
    extra_metadata = {
        key: value for key, value in metadata.items() if key not in known_keys
    }
    return KnowledgeDocument(
        document_id=metadata["document_id"],
        title=metadata["title"],
        issuer=metadata["issuer"],
        document_type=metadata["document_type"],
        version=metadata["version"],
        source_url=metadata["source_url"],
        retrieved_at=_required_date(metadata, "retrieved_at"),
        status=status,
        content=content.strip(),
        content_hash=sha256(normalized.encode("utf-8")).hexdigest(),
        effective_from=effective_from,
        effective_to=effective_to,
        metadata=extra_metadata,
    )


def _split_front_matter(
    text: str,
    path: Path,
) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path.name} 缺少起始 front matter 分隔線")
    try:
        closing_index = next(
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.strip() == "---"
        )
    except StopIteration as exc:
        raise ValueError(f"{path.name} 缺少結束 front matter 分隔線") from exc

    metadata: dict[str, str] = {}
    for number, line in enumerate(lines[1:closing_index], start=2):
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(f"front matter 第 {number} 行格式錯誤")
        key, raw_value = line.split(":", 1)
        key = key.strip()
        value = raw_value.strip()
        if not key or not value:
            raise ValueError(f"front matter 第 {number} 行不可為空")
        if key in metadata:
            raise ValueError(f"front matter 欄位重複：{key}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        metadata[key] = value
    return metadata, "\n".join(lines[closing_index + 1 :])


def _required_date(metadata: dict[str, str], key: str) -> date:
    try:
        return date.fromisoformat(metadata[key])
    except ValueError as exc:
        raise ValueError(f"{key} 必須使用 YYYY-MM-DD") from exc


def _optional_date(metadata: dict[str, str], key: str) -> date | None:
    value = metadata.get(key)
    if value is None:
        return None
    return _required_date(metadata, key)
