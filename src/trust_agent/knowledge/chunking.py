import re
from dataclasses import dataclass
from hashlib import sha256

from trust_agent.knowledge.documents import KnowledgeDocument


@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str
    document_id: str
    section_path: str
    chunk_index: int
    content: str
    content_hash: str
    metadata: dict[str, str]


def chunk_document(
    document: KnowledgeDocument,
    *,
    max_chars: int = 1200,
    overlap_chars: int = 120,
) -> list[KnowledgeChunk]:
    """優先依 Markdown 標題切塊，過長段落才使用字元視窗。"""

    if max_chars < 200:
        raise ValueError("max_chars 不可小於 200")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars 必須介於 0 與 max_chars 之間")

    sections = _markdown_sections(document.content)
    chunks: list[KnowledgeChunk] = []
    for section_path, body in sections:
        prefix = f"{section_path}\n\n"
        available = max_chars - len(prefix)
        if available < 100:
            raise ValueError(f"章節路徑過長：{section_path}")
        for piece in _split_text(body, available, min(overlap_chars, available - 1)):
            content = f"{prefix}{piece}".strip()
            content_hash = sha256(content.encode("utf-8")).hexdigest()
            index = len(chunks)
            identity = (
                f"{document.document_id}\0{index}\0"
                f"{section_path}\0{content_hash}"
            )
            chunks.append(
                KnowledgeChunk(
                    chunk_id="chunk_" + sha256(
                        identity.encode("utf-8")
                    ).hexdigest(),
                    document_id=document.document_id,
                    section_path=section_path,
                    chunk_index=index,
                    content=content,
                    content_hash=content_hash,
                    metadata={"document_version": document.version},
                )
            )
    if not chunks:
        raise ValueError(f"文件沒有可建立索引的內容：{document.document_id}")
    return chunks


def _markdown_sections(content: str) -> list[tuple[str, str]]:
    heading_stack: list[tuple[int, str]] = []
    current_path = "未命名章節"
    current_lines: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_path, body))
        current_lines.clear()

    for line in content.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match is None:
            current_lines.append(line)
            continue
        flush()
        level = len(match.group(1))
        title = match.group(2).strip()
        heading_stack = [item for item in heading_stack if item[0] < level]
        heading_stack.append((level, title))
        current_path = " > ".join(item[1] for item in heading_stack)
    flush()
    return sections


def _split_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    normalized = text.strip()
    if len(normalized) <= max_chars:
        return [normalized]

    pieces: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + max_chars, len(normalized))
        if end < len(normalized):
            candidates = [
                normalized.rfind(separator, start, end)
                for separator in ("\n\n", "。", "；", "\n")
            ]
            boundary = max(candidates)
            if boundary > start + max_chars // 2:
                end = boundary + 1
        piece = normalized[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(normalized):
            break
        start = max(end - overlap_chars, start + 1)
    return pieces
