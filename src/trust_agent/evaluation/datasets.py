import json
from importlib.resources import files
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from trust_agent.evaluation.follow_up_eval import FollowUpEvalCase
from trust_agent.evaluation.intake_eval import IntakeEvalCase
from trust_agent.evaluation.routing_eval import RoutingCase
from trust_agent.evaluation.schemas import (
    ExtractionCase,
    RetrievalCase,
    WorkflowCase,
)


DatasetCase = TypeVar("DatasetCase", bound=BaseModel)


def _read_jsonl(
    text: str,
    model_type: type[DatasetCase],
) -> list[DatasetCase]:
    cases: list[DatasetCase] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            cases.append(model_type.model_validate(payload))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(
                f"評估資料第 {line_number} 行格式錯誤：{exc}"
            ) from exc
    case_ids = [case.case_id for case in cases]
    duplicate_ids = sorted(
        case_id for case_id in set(case_ids) if case_ids.count(case_id) > 1
    )
    if duplicate_ids:
        raise ValueError(
            "評估資料包含重複 case_id：" + "、".join(duplicate_ids)
        )
    return cases


def _dataset_text(filename: str, path: Path | None) -> str:
    if path is not None:
        return path.read_text(encoding="utf-8")
    resource = files("trust_agent.evaluation").joinpath(
        "datasets",
        filename,
    )
    return resource.read_text(encoding="utf-8")


def load_extraction_cases(
    path: Path | None = None,
) -> list[ExtractionCase]:
    return _read_jsonl(
        _dataset_text("extraction_cases.jsonl", path),
        ExtractionCase,
    )


def load_workflow_cases(
    path: Path | None = None,
) -> list[WorkflowCase]:
    return _read_jsonl(
        _dataset_text("workflow_cases.jsonl", path),
        WorkflowCase,
    )


def load_retrieval_cases(
    path: Path | None = None,
) -> list[RetrievalCase]:
    return _read_jsonl(
        _dataset_text("retrieval_cases.jsonl", path),
        RetrievalCase,
    )


def load_follow_up_cases(path: Path | None = None) -> list[FollowUpEvalCase]:
    return _read_jsonl(_dataset_text("follow_up_cases.jsonl", path), FollowUpEvalCase)


def load_routing_cases(path: Path | None = None) -> list[RoutingCase]:
    return _read_jsonl(_dataset_text("routing_cases.jsonl", path), RoutingCase)


def load_intake_cases(path: Path | None = None) -> list[IntakeEvalCase]:
    return _read_jsonl(_dataset_text("intake_cases.jsonl", path), IntakeEvalCase)
