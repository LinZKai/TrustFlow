from langgraph.types import interrupt

from trust_agent.follow_up import (
    MAX_QUESTIONS_PER_ISSUE,
    FollowUpInterviewer,
)
from trust_agent.state import UnderwritingState, VerificationState


def _copy_verification(state: UnderwritingState) -> VerificationState:
    verification = state["verification"]
    return {
        "issues": [
            {**issue, "exchanges": list(issue["exchanges"])}
            for issue in verification["issues"]
        ],
        "pending_issue_index": verification["pending_issue_index"],
        "pending_question": verification["pending_question"],
    }


def create_plan_follow_up_node(interviewer: FollowUpInterviewer):
    """決定下一個釐清追問。

    與提問節點分開：模型產生的問題先寫入 checkpoint，resume 時提問節點重新執行
    只會讀取同一題，不會再呼叫模型產生不同的問題。
    """

    def plan_follow_up(state: UnderwritingState) -> dict:
        verification = _copy_verification(state)
        verification["pending_issue_index"] = None
        verification["pending_question"] = None

        for index, issue in enumerate(verification["issues"]):
            if issue["resolution"] != "follow_up" or issue["status"] == "closed":
                continue
            can_ask = len(issue["exchanges"]) < MAX_QUESTIONS_PER_ISSUE
            decision = interviewer.next_turn(
                issue,
                state["application"].get(issue["field_name"]),
                can_ask,
            )
            if decision.question and can_ask:
                verification["pending_issue_index"] = index
                verification["pending_question"] = decision.question
                break
            issue["status"] = "closed"
            issue["applicant_note"] = decision.applicant_note

        return {"verification": verification}

    return plan_follow_up


def ask_follow_up(state: UnderwritingState) -> dict:
    """提出規劃好的追問，並把回答記到對應的待釐清事項。"""

    verification = _copy_verification(state)
    index = verification["pending_issue_index"]
    question = verification["pending_question"]
    if index is None or question is None:
        raise RuntimeError("目前沒有待提出的追問")
    issue = verification["issues"][index]

    answer = interrupt(
        {
            "type": "follow_up_question",
            "application_id": state["application_id"],
            "question": question,
            "field": issue["field_name"],
            "code": f"FOLLOW_UP_{issue['code'].upper()}",
        }
    )

    conversation = dict(
        state.get("conversation", {"turns": [], "pending_turn_id": None})
    )
    turns = list(conversation.get("turns", []))
    turns.append(
        {
            "turn_id": f"turn-{len(turns) + 1}",
            "role": "assistant",
            "content": question,
            "question_code": f"FOLLOW_UP_{issue['code'].upper()}",
            "target_field": issue["field_name"],
        }
    )
    answer_turn_id = f"turn-{len(turns) + 1}"
    turns.append({"turn_id": answer_turn_id, "role": "user", "content": str(answer)})
    conversation["turns"] = turns

    issue["exchanges"].append(
        {"question": question, "answer": str(answer), "answer_turn_id": answer_turn_id}
    )
    verification["pending_issue_index"] = None
    verification["pending_question"] = None
    return {"conversation": conversation, "verification": verification}


def route_after_follow_up_planning(state: UnderwritingState) -> str:
    if state["verification"]["pending_question"]:
        return "ask_follow_up"
    return "assess_data_readiness"
