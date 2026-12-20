from pathlib import Path

import pytest

from trust_agent.knowledge.chunking import chunk_document
from trust_agent.knowledge.documents import load_markdown_document
from trust_agent.knowledge.ingestion import validate_directory


KNOWLEDGE_DIR = Path("data/knowledge")


def test_curated_knowledge_documents_are_valid() -> None:
    document_count, chunk_count = validate_directory(KNOWLEDGE_DIR)

    assert document_count == 3
    assert chunk_count == 13


def test_document_metadata_and_chunks_are_traceable() -> None:
    path = KNOWLEDGE_DIR / "fsc-unsecured-loan-contract.md"
    document = load_markdown_document(path)
    first_run = chunk_document(document)
    second_run = chunk_document(document)

    assert document.document_id == "fsc-unsecured-loan-contract"
    assert document.source_url.startswith("https://law.fsc.gov.tw/")
    assert first_run[0].section_path.endswith("利率與調整方式")
    assert first_run[0].document_id == document.document_id
    assert [chunk.chunk_id for chunk in first_run] == [
        chunk.chunk_id for chunk in second_run
    ]


def test_document_rejects_missing_required_metadata(tmp_path: Path) -> None:
    path = tmp_path / "invalid.md"
    path.write_text(
        "---\ndocument_id: invalid\n---\n# 標題\n\n內容",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="缺少 metadata"):
        load_markdown_document(path)
