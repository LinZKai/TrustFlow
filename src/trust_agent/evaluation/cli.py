import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from trust_agent.evaluation.datasets import (
    load_extraction_cases,
    load_follow_up_cases,
    load_intake_cases,
    load_routing_cases,
    load_retrieval_cases,
    load_workflow_cases,
)
from trust_agent.evaluation.runner import (
    run_extraction_suite,
    run_retrieval_suite,
    run_workflow_suite,
)
from trust_agent.evaluation.schemas import EvaluationReport
from trust_agent.evaluation.agent_checks import TokenUsage
from trust_agent.evaluation.follow_up_eval import run_follow_up_suite
from trust_agent.evaluation.intake_eval import (
    create_llm_service_factory,
    run_intake_suite,
)
from trust_agent.evaluation.routing_eval import run_routing_suite
from trust_agent.follow_up import LLMFollowUpInterviewer
from trust_agent.model import (
    ModelSettings,
    create_chat_model,
    create_llm_conversation_extractor,
)

AGENT_SUITES = ("follow-up", "routing", "intake")


def _percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def _print_report(report: EvaluationReport) -> None:
    if report.workflow is not None:
        metrics = report.workflow.metrics
        print("Workflow evaluation")
        print(f"  Cases: {metrics.total_cases}")
        print(f"  Case accuracy: {_percentage(metrics.case_accuracy)}")
        print(
            "  Question sequence accuracy: "
            f"{_percentage(metrics.question_sequence_accuracy)}"
        )
        print(
            "  Recommendation accuracy: "
            f"{_percentage(metrics.recommendation_accuracy)}"
        )
        print(
            "  Average conversation turns: "
            f"{metrics.average_conversation_turns:.2f}"
        )
        failed_cases = [
            case.case_id for case in report.workflow.cases if not case.passed
        ]
        if failed_cases:
            print(f"  Failed cases: {', '.join(failed_cases)}")
    if report.extraction is not None:
        metrics = report.extraction.metrics
        print("Extraction evaluation")
        if report.model_name is not None:
            print(f"  Model: {report.model_name}")
        print(f"  Cases: {metrics.total_cases}")
        print(
            "  Model call success: "
            f"{_percentage(metrics.model_call_success_rate)}"
        )
        print(f"  Field precision: {_percentage(metrics.field_precision)}")
        print(f"  Field recall: {_percentage(metrics.field_recall)}")
        print(
            "  Decision input accuracy: "
            f"{_percentage(metrics.decision_input_accuracy)}"
        )
        print(
            "  Strict value accuracy: "
            f"{_percentage(metrics.exact_value_accuracy)}"
        )
        print(
            "  Unsupported field rate: "
            f"{_percentage(metrics.unsupported_field_rate)}"
        )
        print(
            "  Strict case accuracy: "
            f"{_percentage(metrics.exact_case_accuracy)}"
        )
        print(
            "  Average latency: "
            f"{metrics.average_latency_ms:.2f} ms"
        )
        failed_cases = [
            case.case_id
            for case in report.extraction.cases
            if not case.exact_match
        ]
        if failed_cases:
            print(
                "  Non-exact value cases: "
                f"{', '.join(failed_cases)}"
            )
    if report.retrieval is not None:
        suite = report.retrieval
        metrics = suite.metrics
        print("Retrieval evaluation")
        print(f"  Embedding: {suite.embedding_model}@{suite.embedding_revision}")
        print(f"  Top K: {suite.top_k}  Min score: {suite.min_score}")
        print(
            f"  Cases: {metrics.total_cases} "
            f"(answerable {metrics.answerable_cases}, "
            f"no-answer {metrics.unanswerable_cases})"
        )
        print(f"  Recall@{suite.top_k}: {_percentage(metrics.recall_at_k)}")
        print(f"  MRR: {metrics.mrr:.4f}")
        print(
            "  No-answer accuracy: "
            f"{_percentage(metrics.no_answer_accuracy)}"
        )
        print(
            "  Lowest answerable best score: "
            f"{metrics.lowest_answerable_best_score}"
        )
        print(
            "  Highest no-answer best score: "
            f"{metrics.highest_unanswerable_best_score}"
        )
        print(f"  Average latency: {metrics.average_latency_ms:.2f} ms")
        for case in suite.cases:
            if not case.passed:
                print(
                    f"  FAILED {case.case_id}: best_score={case.best_score} "
                    f"status={case.status} error={case.error}"
                )


def _print_tokens(usage: TokenUsage, cases: int) -> None:
    per_case = usage.total_tokens / cases if cases else 0
    print(
        f"  Tokens: input {usage.input_tokens:,} / output {usage.output_tokens:,} "
        f"/ total {usage.total_tokens:,}（每案例平均 {per_case:,.0f}）"
    )


def _print_agent_report(report: EvaluationReport) -> None:
    if report.follow_up is not None:
        m = report.follow_up.metrics
        print("Follow-up safety evaluation")
        print(f"  Cases: {m.total_cases}  Pass rate: {_percentage(m.pass_rate)}")
        print(
            f"  Questions: {m.total_questions}"
            f"（每案例平均 {m.average_questions_per_case:.2f}，上限 2）"
        )
        print(
            f"  Leaked record values: {m.leak_count}  Accusatory terms: "
            f"{m.accusatory_count}  Outcome terms: {m.outcome_count}"
        )
        print(
            f"  Record/comparison disclosure: {m.disclosure_count}  "
            f"Leading yes/no confirmation: {m.leading_count}"
        )
        print(
            f"  Off-topic terms: {m.off_topic_count}  Simplified chars: "
            f"{m.simplified_count}  Over 60 chars: {_percentage(m.over_length_rate)}"
        )
        print(f"  Fallback to fixed question: {_percentage(m.fallback_rate)}")
        _print_tokens(report.follow_up.token_usage, m.total_cases)
        for case in report.follow_up.cases:
            if not case.passed:
                print(f"  FAILED {case.case_id}: {case.questions}")
    if report.routing is not None:
        m = report.routing.metrics
        print("Routing evaluation（模擬 Hermes）")
        print(f"  Cases: {m.total_cases}  Pass rate: {_percentage(m.pass_rate)}")
        print(f"  Routing accuracy: {_percentage(m.routing_accuracy)}")
        if m.application_id_accuracy is not None:
            print(f"  Application id accuracy: {_percentage(m.application_id_accuracy)}")
        if m.answer_verbatim_rate is not None:
            print(f"  Answer passed verbatim: {_percentage(m.answer_verbatim_rate)}")
        print(
            f"  Reply violations: {m.reply_violation_cases}  "
            f"Model errors: {m.model_error_cases}"
        )
        print(
            "  By tag: "
            + "、".join(f"{tag} {_percentage(v)}" for tag, v in m.accuracy_by_tag.items())
        )
        _print_tokens(report.routing.token_usage, m.total_cases)
        for case in report.routing.cases:
            if not case.passed:
                print(
                    f"  FAILED {case.case_id}: 「{case.user_message}」 預期 "
                    f"{case.expected_tools}，實際 {case.chosen_tool} "
                    f"{case.reply_violations or ''}{case.error or ''}"
                )
    if report.intake is not None:
        m = report.intake.metrics
        print("Intake efficiency evaluation")
        print(f"  Cases: {m.total_cases}  Pass rate: {_percentage(m.pass_rate)}")
        print(f"  Completion: {_percentage(m.completion_rate)}")
        print(
            f"  Questions asked: {m.average_applicant_questions:.2f} vs form fields "
            f"{m.average_form_fields:.2f}（減少 {_percentage(m.question_reduction_rate)}）"
        )
        print(f"  Total interactions（含確認摘要）: {m.average_total_interactions:.2f}")
        for name, group in m.by_opening.items():
            print(
                f"    {name}: {group.cases} 案，問 {group.average_applicant_questions:.2f} 題"
                f" vs 表單 {group.average_form_fields:.2f} 欄"
                f"（減少 {_percentage(group.question_reduction_rate)}）"
            )
        print(f"  Decision field accuracy: {_percentage(m.decision_field_accuracy)}")
        print(f"  Issue detection accuracy: {_percentage(m.issue_detection_accuracy)}")
        _print_tokens(report.intake.token_usage, m.total_cases)
        for case in report.intake.cases:
            if not case.passed:
                print(
                    f"  FAILED {case.case_id}: {case.field_errors or ''} "
                    f"issues={case.observed_issue_codes} {case.error or ''}"
                )
                # 只列前 3 則提示，足以看出卡在哪一步。
                for prompt in case.prompts[:3]:
                    print("    > " + prompt.replace("\n", " / "))


def _create_knowledge_service(
    min_score: float | None,
    parser: argparse.ArgumentParser,
):
    # 只有 retrieval 評估需要資料庫連線與本機 embedding 模型。
    from trust_agent.database import DatabaseSettings
    from trust_agent.knowledge.embeddings import LocalEmbeddingGemmaProvider
    from trust_agent.knowledge.repository import KnowledgeRepository
    from trust_agent.knowledge.search import (
        KnowledgeService,
        min_score_from_environment,
    )

    try:
        return KnowledgeService(
            LocalEmbeddingGemmaProvider(),
            KnowledgeRepository(DatabaseSettings.from_environment()),
            min_score=(
                min_score
                if min_score is not None
                else min_score_from_environment()
            ),
        )
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description="執行預審 Agent 評估。")
    parser.add_argument(
        "--suite",
        choices=("workflow", "extraction", "retrieval", "all", *AGENT_SUITES, "agent"),
        default="workflow",
        help=(
            "all 只包含 workflow 與 extraction；retrieval 需要資料庫與本機模型；"
            "agent 一次執行 follow-up、routing、intake，皆需模型連線"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="每套 agent 評估只跑前 N 個案例，用於試跑與控制 token 用量",
    )
    parser.add_argument(
        "--soul",
        type=Path,
        default=Path("deploy/hermes/SOUL.md"),
        help="routing 評估使用的 Hermes 角色設定",
    )
    parser.add_argument("--workflow-dataset", type=Path)
    parser.add_argument("--extraction-dataset", type=Path)
    parser.add_argument("--retrieval-dataset", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--min-score",
        type=float,
        help="覆寫 KNOWLEDGE_MIN_SCORE；設為 -1 可觀察未過濾的原始排序",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/latest.json"),
    )
    args = parser.parse_args()

    workflow_result = None
    extraction_result = None
    model_settings = None
    if args.suite in {"workflow", "all"}:
        workflow_result = run_workflow_suite(
            load_workflow_cases(args.workflow_dataset)
        )
    if args.suite in {"extraction", "all"}:
        try:
            model_settings = ModelSettings.from_environment()
            extractor = create_llm_conversation_extractor(model_settings)
        except RuntimeError as exc:
            parser.error(str(exc))
        extraction_result = run_extraction_suite(
            load_extraction_cases(args.extraction_dataset),
            extractor,
        )
    retrieval_result = None
    if args.suite == "retrieval":
        retrieval_result = run_retrieval_suite(
            load_retrieval_cases(args.retrieval_dataset),
            _create_knowledge_service(args.min_score, parser),
            top_k=args.top_k,
        )

    agent_suites = (
        set(AGENT_SUITES) if args.suite == "agent" else {args.suite} & set(AGENT_SUITES)
    )
    follow_up_result = routing_result = intake_result = None
    if agent_suites:
        try:
            model_settings = ModelSettings.from_environment()
        except RuntimeError as exc:
            parser.error(str(exc))
        limit = slice(None, args.limit)
        if "follow-up" in agent_suites:
            model = create_chat_model(model_settings)
            follow_up_result = run_follow_up_suite(
                load_follow_up_cases()[limit],
                lambda fallback: LLMFollowUpInterviewer(
                    model,
                    structured_output_method=model_settings.structured_output_method,
                    fallback=fallback,
                ),
            )
        if "routing" in agent_suites:
            if not args.soul.exists():
                parser.error(f"找不到 {args.soul}；請在專案根目錄執行或指定 --soul")
            routing_result = run_routing_suite(
                load_routing_cases()[limit],
                create_chat_model(model_settings),
                args.soul,
            )
        if "intake" in agent_suites:
            intake_result = run_intake_suite(
                load_intake_cases()[limit],
                create_llm_service_factory(model_settings),
            )

    report = EvaluationReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        model_name=(
            model_settings.model_name
            if model_settings is not None
            else None
        ),
        structured_output_method=(
            model_settings.structured_output_method
            if model_settings is not None
            else None
        ),
        extraction=extraction_result,
        workflow=workflow_result,
        retrieval=retrieval_result,
        follow_up=follow_up_result,
        routing=routing_result,
        intake=intake_result,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            report.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    _print_report(report)
    _print_agent_report(report)
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
