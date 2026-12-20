from trust_agent.state import UnderwritingState


def route_from_start(state: UnderwritingState) -> str:
    """有待處理的對話回合時建立草稿，否則使用既有申請資料。"""

    conversation = state.get("conversation", {})
    if conversation.get("pending_turn_id"):
        return "update_draft_from_conversation"
    return "initialize_field_evidence"


def route_after_draft_update(state: UnderwritingState) -> str:
    error = state.get("workflow_error")
    if error and error["category"] == "conversation_extraction":
        return "retry_conversation_extraction"
    return "evaluate_intake_status"


def route_after_intake_evaluation(state: UnderwritingState) -> str:
    draft = state.get("draft") or {"fields": {}, "warnings": []}
    if draft["warnings"]:
        return "ask_draft_clarification"
    if state.get("interview", {}).get("current_question"):
        return "ask_draft_question"
    return "confirm_draft_application"


def route_after_application_confirmation(state: UnderwritingState) -> str:
    if state["case_stage"] == "collecting_missing_fields":
        return "initialize_field_evidence"
    return "update_draft_from_conversation"


def route_after_question_planning(state: UnderwritingState) -> str:
    if state.get("interview", {}).get("current_question"):
        return "ask_next_question"
    return "reconcile_bank_records"


def route_after_answer(state: UnderwritingState) -> str:
    error = state.get("workflow_error")
    if error:
        if error["category"] == "answer_normalization":
            return "retry_model_call"
        if error["category"] == "input_validation":
            return "ask_next_question"
    return "plan_next_question"
