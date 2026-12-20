import argparse
from pathlib import Path
from typing import Sequence

from trust_agent.database import DatabaseSettings
from trust_agent.knowledge.embeddings import LocalEmbeddingGemmaProvider
from trust_agent.knowledge.ingestion import ingest_directory, validate_directory
from trust_agent.knowledge.repository import KnowledgeRepository


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TrustFlow 規範知識庫工具")
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest = subparsers.add_parser("ingest", help="驗證並匯入 Markdown 文件")
    ingest.add_argument("directory", type=Path)
    ingest.add_argument(
        "--dry-run",
        action="store_true",
        help="只驗證格式與切塊，不連線資料庫或載入模型",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "ingest":
        raise RuntimeError("未知的知識庫命令")

    if args.dry_run:
        document_count, chunk_count = validate_directory(args.directory)
        print(f"驗證完成：{document_count} 份文件，{chunk_count} 個 chunks")
        return 0

    settings = DatabaseSettings.from_environment()
    repository = KnowledgeRepository(settings)
    repository.setup()
    provider = LocalEmbeddingGemmaProvider()
    report = ingest_directory(args.directory, provider, repository)
    print(
        "匯入完成："
        f"新增 {report.created}，更新 {report.updated}，"
        f"略過 {report.skipped}，寫入 chunks {report.chunks_written}，"
        f"失敗 {len(report.failures)}"
    )
    for failure in report.failures:
        print(f"- {failure.path}: {failure.error}")
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
