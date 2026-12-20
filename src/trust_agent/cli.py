import argparse
import json
import sys

from trust_agent.answer_normalizers import StrictAnswerNormalizer
from trust_agent.contracts import StartApplicationRequest, WorkflowPrompt
from trust_agent.model import (
    create_llm_answer_normalizer,
    create_llm_conversation_extractor,
)
from trust_agent.persistence import open_persistence
from trust_agent.scenarios import SCENARIOS
from trust_agent.service import UnderwritingService


def prompt_for_interrupt(prompt: WorkflowPrompt) -> str:
    """將產品層提示轉成 CLI 使用者輸入。"""

    if prompt.prompt_type == "model_retry":
        print(f"模型服務錯誤：{prompt.error}")
        print(prompt.question)
        input("> ")
        return "retry"

    if prompt.error:
        print(f"輸入錯誤：{prompt.error}")
    print(prompt.question)
    return input("> ")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="執行線上預審工作流程。")
    parser.add_argument("--scenario", choices=SCENARIOS, default="pass")
    parser.add_argument(
        "--thread-id",
        help="流程識別碼；未提供時使用案件編號。",
    )
    parser.add_argument(
        "--answer-mode",
        choices=("strict", "llm"),
        default="strict",
        help="回答正規化方式；llm 需要模型環境變數。",
    )
    parser.add_argument(
        "--show-state",
        action="store_true",
        help="在報告前顯示完整的最終 State。",
    )
    parser.add_argument(
        "--persistence",
        choices=("memory", "postgres"),
        default="memory",
        help="checkpoint 儲存方式；postgres 需要資料庫環境變數。",
    )
    parser.add_argument(
        "--continue-thread",
        help="從 PostgreSQL 恢復既有 thread，不重新建立初始案件。",
    )
    parser.add_argument(
        "--exit-on-interrupt",
        action="store_true",
        help="保存 interrupt 後正常結束，供跨程序恢復測試。",
    )
    args = parser.parse_args()

    scenario = SCENARIOS[args.scenario]
    if args.continue_thread and args.persistence != "postgres":
        parser.error("--continue-thread 必須搭配 --persistence postgres")
    if args.scenario == "conversation" and not args.continue_thread:
        if args.answer_mode != "llm":
            parser.error("conversation 情境需要使用 --answer-mode llm")
    thread_id = (
        args.continue_thread
        or args.thread_id
        or scenario["application_id"]
    )
    try:
        if args.answer_mode == "llm":
            answer_normalizer = create_llm_answer_normalizer()
            application_extractor = create_llm_conversation_extractor()
        else:
            answer_normalizer = StrictAnswerNormalizer()
            application_extractor = None
    except RuntimeError as exc:
        parser.error(str(exc))

    initial_message = None
    if args.scenario == "conversation" and not args.continue_thread:
        initial_message = input(
            "請說明您的申請需求；可一次提供申請金額、用途、工作與收入等資訊。\n> "
        )
    try:
        persistence_context = open_persistence(args.persistence)
        with persistence_context as resources:
            service = UnderwritingService.create(
                resources.checkpointer,
                case_repository=resources.case_repository,
                answer_normalizer=answer_normalizer,
                application_extractor=application_extractor,
            )

            if args.continue_thread:
                snapshot = service.get_workflow_snapshot(thread_id)
                if not snapshot.values:
                    parser.error(f"找不到 thread：{thread_id}")
                if not snapshot.interrupts and snapshot.next:
                    parser.error("既有 thread 目前沒有可恢復的 interrupt")
                workflow_result = service.get_application_result(thread_id)
            else:
                workflow_result = service.start_application(
                    StartApplicationRequest(
                        initial_message=initial_message,
                        known_application=scenario["application"],
                        application_id=scenario["application_id"],
                        thread_id=thread_id,
                    )
                )

            while workflow_result.prompt is not None:
                if args.exit_on_interrupt:
                    print(workflow_result.prompt.question)
                    print(
                        "流程已保存。可使用以下指令繼續：\n"
                        f"python -m trust_agent.cli --persistence postgres --continue-thread {thread_id}"
                    )
                    return
                workflow_result = service.continue_application(
                    thread_id,
                    prompt_for_interrupt(workflow_result.prompt),
                )

            snapshot = service.get_workflow_snapshot(thread_id)
            result = snapshot.values
    except RuntimeError as exc:
        parser.error(str(exc))

    if args.show_state:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print()
    if workflow_result.assessment is None:
        parser.error("流程結束但沒有產生 assessment")
    print(workflow_result.assessment["report_text"])


if __name__ == "__main__":
    main()

