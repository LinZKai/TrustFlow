from collections.abc import Callable
from datetime import date
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from trust_agent.answer_normalizers import AnswerNormalizer
from trust_agent.case_factory import (
    create_application_identifiers,
    create_initial_state,
)
from trust_agent.conversation import ConversationExtractor
from trust_agent.contracts import (
    StartApplicationRequest,
    WorkflowPrompt,
    WorkflowResult,
)
from trust_agent.database import CaseRepository
from trust_agent.follow_up import FollowUpInterviewer
from trust_agent.errors import (
    ApplicationActionConflictError,
    ApplicationNotFoundError,
)
from trust_agent.graph import build_underwriting_graph
from trust_agent.state import UnderwritingState


class UnderwritingService:
    """提供 CLI、API 與 Agent runtime 共用的預審工作流程入口。"""

    def __init__(
        self,
        graph: Any,
        case_repository: CaseRepository | None = None,
    ) -> None:
        self._graph = graph
        self._case_repository = case_repository
        self._thread_ids: dict[str, str] = {}

    @classmethod
    def create(
        cls,
        checkpointer: BaseCheckpointSaver,
        case_repository: CaseRepository | None = None,
        answer_normalizer: AnswerNormalizer | None = None,
        application_extractor: ConversationExtractor | None = None,
        follow_up_interviewer: FollowUpInterviewer | None = None,
        today: Callable[[], date] = date.today,
    ) -> "UnderwritingService":
        """以注入的基礎設施建立服務；Graph 只在服務建立時編譯一次。"""

        graph = build_underwriting_graph(
            checkpointer,
            answer_normalizer=answer_normalizer,
            application_extractor=application_extractor,
            follow_up_interviewer=follow_up_interviewer,
            today=today,
        )
        return cls(graph, case_repository)

    def start_application(
        self,
        request: StartApplicationRequest,
    ) -> WorkflowResult:
        """從正式對外輸入建立並啟動案件。"""

        application_id, thread_id = create_application_identifiers(request)
        initial_state = create_initial_state(request, application_id)
        result = self._invoke(initial_state, thread_id)
        self._thread_ids[application_id] = thread_id
        return self._to_workflow_result(result, thread_id)

    def continue_application(
        self,
        thread_id: str,
        user_input: Any,
    ) -> WorkflowResult:
        """提供目前待處理問題的回答，並回傳下一個產品狀態。"""

        result = self._invoke(Command(resume=user_input), thread_id)
        return self._to_workflow_result(result, thread_id)

    def continue_application_by_id(
        self,
        application_id: str,
        user_input: Any,
        customer_id: str | None = None,
    ) -> WorkflowResult:
        """以產品案件編號提交申請人回答。"""

        current = self.get_application_by_id(application_id, customer_id)
        if current.status != "awaiting_applicant_input":
            raise ApplicationActionConflictError(
                f"案件 {application_id} 目前不等待申請人輸入"
            )
        return self.continue_application(current.thread_id, user_input)

    def retry_application_by_id(
        self,
        application_id: str,
        customer_id: str | None = None,
    ) -> WorkflowResult:
        """在模型或外部服務恢復後重試原本保留的輸入。"""

        current = self.get_application_by_id(application_id, customer_id)
        if current.status != "awaiting_system_retry":
            raise ApplicationActionConflictError(
                f"案件 {application_id} 目前沒有可重試的系統操作"
            )
        if current.prompt is None:
            # 節點執行中發生非預期錯誤：從最後一個 checkpoint 重新執行該節點。
            result = self._invoke(None, current.thread_id)
            return self._to_workflow_result(result, current.thread_id)
        return self.continue_application(current.thread_id, "retry")

    def get_application_by_id(
        self,
        application_id: str,
        customer_id: str | None = None,
    ) -> WorkflowResult:
        """以產品案件編號取得目前工作流程結果。

        customer_id 由客戶通路帶入時，只能存取自己的案件；不屬於該客戶的案件
        與不存在的案件回傳相同錯誤，避免透露案件是否存在。None 代表內部通路。
        """

        thread_id = self._resolve_thread_id(application_id)
        result = self.get_application_result(thread_id)
        if customer_id is not None and result.customer_id != customer_id:
            raise ApplicationNotFoundError(f"找不到案件：{application_id}")
        return result

    def list_applications(self, limit: int = 50) -> list[WorkflowResult]:
        """列出最近的案件，供內部審核通路使用；客戶通路不得呼叫。"""

        if self._case_repository is not None:
            thread_ids = self._case_repository.list_recent_thread_ids(limit)
        else:
            thread_ids = list(reversed(self._thread_ids.values()))[:limit]
        return [self.get_application_result(tid) for tid in thread_ids]

    def list_applications_for_customer(
        self,
        customer_id: str,
    ) -> list[WorkflowResult]:
        """列出登入客戶自己的案件，最新的在前。"""

        if self._case_repository is not None:
            thread_ids = self._case_repository.list_thread_ids_for_customer(
                customer_id
            )
        else:
            thread_ids = list(reversed(self._thread_ids.values()))
        results = [self.get_application_result(tid) for tid in thread_ids]
        return [r for r in results if r.customer_id == customer_id]

    def get_application_result(self, thread_id: str) -> WorkflowResult:
        """將既有 checkpoint 投影成介面層可使用的結果。"""

        snapshot = self.get_workflow_snapshot(thread_id)
        if not snapshot.values:
            raise RuntimeError(f"找不到 thread：{thread_id}")
        return self._to_workflow_result(
            snapshot.values,
            thread_id,
            interrupts=snapshot.interrupts,
            stalled=bool(snapshot.next) and not snapshot.interrupts,
        )

    def start_case(
        self,
        initial_state: UnderwritingState,
        thread_id: str,
    ) -> UnderwritingState:
        """啟動新案件，並保存本次執行後的業務案件快照。"""

        return self._invoke(initial_state, thread_id)

    def resume_case(
        self,
        thread_id: str,
        user_input: Any,
    ) -> UnderwritingState:
        """以外部輸入恢復既有 interrupt。"""

        return self._invoke(Command(resume=user_input), thread_id)

    def get_workflow_snapshot(self, thread_id: str):
        """取得 thread 的 LangGraph 執行位置，供介面判斷如何恢復。"""

        return self._graph.get_state(self._config(thread_id))

    def get_case(self, application_id: str) -> dict[str, Any] | None:
        """取得可供後台或 API 查詢的業務案件快照。"""

        if self._case_repository is None:
            return None
        return self._case_repository.get_case(application_id)

    def _resolve_thread_id(self, application_id: str) -> str:
        if thread_id := self._thread_ids.get(application_id):
            return thread_id
        if self._case_repository is not None:
            case = self._case_repository.get_case(application_id)
            if case is not None:
                thread_id = str(case["thread_id"])
                self._thread_ids[application_id] = thread_id
                return thread_id
        raise ApplicationNotFoundError(f"找不到案件：{application_id}")

    def _invoke(
        self,
        graph_input: UnderwritingState | Command | None,
        thread_id: str,
    ) -> UnderwritingState:
        result = self._graph.invoke(
            graph_input,
            config=self._config(thread_id),
        )
        if self._case_repository is not None:
            self._case_repository.save_case(result, thread_id)
        return result

    @staticmethod
    def _to_workflow_result(
        state: UnderwritingState,
        thread_id: str,
        interrupts: Any = None,
        stalled: bool = False,
    ) -> WorkflowResult:
        resolved_interrupts = (
            interrupts
            if interrupts is not None
            else state.get("__interrupt__", [])
        )
        prompt = None
        if resolved_interrupts:
            interrupt_value = resolved_interrupts[0].value
            prompt = WorkflowPrompt(
                prompt_type=interrupt_value["type"],
                question=interrupt_value["question"],
                target_field=interrupt_value.get("field"),
                question_code=interrupt_value.get("code"),
                error=interrupt_value.get("error"),
            )

        if prompt is not None:
            status = (
                "awaiting_system_retry"
                if prompt.prompt_type == "model_retry"
                else "awaiting_applicant_input"
            )
        elif stalled:
            # Graph 尚有待執行節點卻沒有 interrupt，代表上次執行中途失敗。
            status = "awaiting_system_retry"
        elif state["case_stage"] == "awaiting_human_review":
            status = "awaiting_human_review"
        else:
            status = "completed"

        return WorkflowResult(
            application_id=state["application_id"],
            thread_id=thread_id,
            status=status,
            case_stage=state["case_stage"],
            application=dict(state["application"]),
            prompt=prompt,
            assessment=(
                dict(state["assessment"])
                if state.get("assessment") is not None
                else None
            ),
            customer_id=state.get("customer_id"),
            field_evidence=dict(state.get("field_evidence", {})),
        )

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}
