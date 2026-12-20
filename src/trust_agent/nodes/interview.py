from langgraph.types import interrupt

from trust_agent.answer_normalizers import (
    AnswerNormalizationError,
    AnswerNormalizer,
)
from trust_agent.evidence import customer_declared_evidence
from trust_agent.questions import plan_next_question
from trust_agent.state import UnderwritingState


def plan_next_question_node(state: UnderwritingState) -> dict:
    """只保存下一題，不保存可重新計算的完整問題佇列。"""

    interview = dict(
        state.get(
            "interview",
            {
                "current_question": None,
                "pending_answer": None,
                "pending_answer_turn_id": None,
            },
        )
    )
    interview["current_question"] = plan_next_question(state["application"])
    return {
        "interview": interview,
        "case_stage": "collecting_missing_fields",
    }


def ask_next_question(state: UnderwritingState) -> dict:
    """詢問 Planner 選出的單一問題，並記錄問題與回答回合。"""

    interview = dict(state.get("interview", {}))
    question = interview.get("current_question")
    if question is None:
        raise RuntimeError("目前沒有可詢問的問題")

    payload = {
        **question,
        "type": "field_question",
        "application_id": state["application_id"],
        "field": question["target_field"],
    }
    error = state.get("workflow_error")
    if error and error["category"] == "input_validation":
        payload["error"] = error["message"]

    answer = interrupt(payload)
    conversation = dict(
        state.get("conversation", {"turns": [], "pending_turn_id": None})
    )
    turns = list(conversation.get("turns", []))
    turns.append(
        {
            "turn_id": f"turn-{len(turns) + 1}",
            "role": "assistant",
            "content": question["question"],
            "question_code": question["code"],
            "target_field": question["target_field"],
        }
    )
    answer_turn_id = f"turn-{len(turns) + 1}"
    turns.append(
        {
            "turn_id": answer_turn_id,
            "role": "user",
            "content": str(answer),
        }
    )
    conversation["turns"] = turns
    interview.update(
        {
            "pending_answer": str(answer),
            "pending_answer_turn_id": answer_turn_id,
        }
    )
    return {
        "conversation": conversation,
        "interview": interview,
        "workflow_error": None,
    }


def create_apply_answer_node(answer_normalizer: AnswerNormalizer):
    """建立使用指定回答正規化器的 application 更新節點。"""

    def apply_answer(state: UnderwritingState) -> dict:
        interview = dict(state.get("interview", {}))
        question = interview.get("current_question")
        if question is None:
            return {
                "workflow_error": {
                    "category": "input_validation",
                    "message": "目前沒有等待回答的欄位",
                    "retryable": False,
                }
            }

        pending_answer = interview.get("pending_answer")
        if pending_answer is None:
            return {
                "workflow_error": {
                    "category": "input_validation",
                    "message": "回答不可為空白",
                    "retryable": False,
                }
            }

        field_name = question["target_field"]
        try:
            value = answer_normalizer.normalize(field_name, pending_answer)
        except AnswerNormalizationError as exc:
            return {
                "workflow_error": {
                    "category": "answer_normalization",
                    "message": str(exc),
                    "retryable": True,
                }
            }
        except ValueError as exc:
            interview["pending_answer"] = None
            return {
                "interview": interview,
                "workflow_error": {
                    "category": "input_validation",
                    "message": str(exc),
                    "retryable": False,
                },
            }

        application = dict(state["application"])
        application[field_name] = value
        answer_turn_id = interview.get("pending_answer_turn_id")
        evidence_ids = (
            [f"conversation:{answer_turn_id}"] if answer_turn_id else []
        )
        field_evidence = dict(state.get("field_evidence", {}))
        field_evidence[field_name] = customer_declared_evidence(evidence_ids)
        interview = {
            "current_question": None,
            "pending_answer": None,
            "pending_answer_turn_id": None,
        }
        return {
            "application": application,
            "interview": interview,
            "field_evidence": field_evidence,
            "workflow_error": None,
        }

    return apply_answer


def retry_model_call(state: UnderwritingState) -> dict:
    """模型暫時不可用時保留原始回答並暫停。"""

    error = state.get("workflow_error")
    if error is None or not error["retryable"]:
        raise RuntimeError("回答正規化無法重試")
    interrupt(
        {
            "type": "model_retry",
            "application_id": state["application_id"],
            "error": error["message"],
            "question": "模型服務暫時無法使用。確認連線或服務狀態後，按 Enter 重試。",
        }
    )
    return {"workflow_error": None}
