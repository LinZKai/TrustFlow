from collections.abc import Callable
from datetime import date

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from trust_agent.answer_normalizers import (
    AnswerNormalizer,
    StrictAnswerNormalizer,
)
from trust_agent.conversation import ConversationExtractor
from trust_agent.documents import build_document_checklist
from trust_agent.evidence import assess_data_readiness, initialize_field_evidence
from trust_agent.follow_up import FixedFollowUpInterviewer, FollowUpInterviewer
from trust_agent.nodes.follow_up import (
    ask_follow_up,
    create_plan_follow_up_node,
    route_after_follow_up_planning,
)
from trust_agent.nodes.intake import (
    ask_draft_clarification,
    ask_draft_question,
    confirm_draft_application,
    create_update_draft_from_conversation_node,
    evaluate_intake_status,
    retry_conversation_extraction,
)
from trust_agent.nodes.interview import (
    ask_next_question,
    create_apply_answer_node,
    plan_next_question_node,
    retry_model_call,
)
from trust_agent.policy import evaluate_rules
from trust_agent.reporting import render_report
from trust_agent.routing import (
    route_after_answer,
    route_after_application_confirmation,
    route_after_draft_update,
    route_after_intake_evaluation,
    route_after_question_planning,
    route_from_start,
)
from trust_agent.state import UnderwritingState
from trust_agent.verification import create_reconcile_bank_records_node


def build_underwriting_graph(
    checkpointer: BaseCheckpointSaver,
    answer_normalizer: AnswerNormalizer | None = None,
    application_extractor: ConversationExtractor | None = None,
    follow_up_interviewer: FollowUpInterviewer | None = None,
    today: Callable[[], date] = date.today,
):
    """組裝並編譯線上預審 Graph；節點行為由各自模組負責。"""

    resolved_normalizer = answer_normalizer or StrictAnswerNormalizer()
    builder = StateGraph(UnderwritingState)

    builder.add_node(
        "update_draft_from_conversation",
        create_update_draft_from_conversation_node(
            application_extractor, resolved_normalizer
        ),
    )
    builder.add_node("evaluate_intake_status", evaluate_intake_status)
    builder.add_node("ask_draft_question", ask_draft_question)
    builder.add_node("ask_draft_clarification", ask_draft_clarification)
    builder.add_node("confirm_draft_application", confirm_draft_application)
    builder.add_node(
        "retry_conversation_extraction",
        retry_conversation_extraction,
    )
    builder.add_node("initialize_field_evidence", initialize_field_evidence)
    builder.add_node("plan_next_question", plan_next_question_node)
    builder.add_node("ask_next_question", ask_next_question)
    builder.add_node("apply_answer", create_apply_answer_node(resolved_normalizer))
    builder.add_node("retry_model_call", retry_model_call)
    builder.add_node(
        "reconcile_bank_records",
        create_reconcile_bank_records_node(today),
    )
    builder.add_node(
        "plan_follow_up",
        create_plan_follow_up_node(
            follow_up_interviewer or FixedFollowUpInterviewer()
        ),
    )
    builder.add_node("ask_follow_up", ask_follow_up)
    builder.add_node("assess_data_readiness", assess_data_readiness)
    builder.add_node("build_document_checklist", build_document_checklist)
    builder.add_node("evaluate_rules", evaluate_rules)
    builder.add_node("render_report", render_report)

    builder.add_conditional_edges(
        START,
        route_from_start,
        {
            "update_draft_from_conversation": "update_draft_from_conversation",
            "initialize_field_evidence": "initialize_field_evidence",
        },
    )
    builder.add_conditional_edges(
        "update_draft_from_conversation",
        route_after_draft_update,
        {
            "retry_conversation_extraction": "retry_conversation_extraction",
            "evaluate_intake_status": "evaluate_intake_status",
        },
    )
    builder.add_edge(
        "retry_conversation_extraction",
        "update_draft_from_conversation",
    )
    builder.add_conditional_edges(
        "evaluate_intake_status",
        route_after_intake_evaluation,
        {
            "ask_draft_clarification": "ask_draft_clarification",
            "ask_draft_question": "ask_draft_question",
            "confirm_draft_application": "confirm_draft_application",
        },
    )
    builder.add_edge("ask_draft_clarification", "update_draft_from_conversation")
    builder.add_edge("ask_draft_question", "update_draft_from_conversation")
    builder.add_conditional_edges(
        "confirm_draft_application",
        route_after_application_confirmation,
        {
            "initialize_field_evidence": "initialize_field_evidence",
            "update_draft_from_conversation": "update_draft_from_conversation",
        },
    )
    builder.add_edge("initialize_field_evidence", "plan_next_question")
    builder.add_conditional_edges(
        "plan_next_question",
        route_after_question_planning,
        {
            "reconcile_bank_records": "reconcile_bank_records",
            "ask_next_question": "ask_next_question",
        },
    )
    builder.add_edge("ask_next_question", "apply_answer")
    builder.add_conditional_edges(
        "apply_answer",
        route_after_answer,
        {
            "ask_next_question": "ask_next_question",
            "retry_model_call": "retry_model_call",
            "plan_next_question": "plan_next_question",
        },
    )
    builder.add_edge("retry_model_call", "apply_answer")
    # 比對本行紀錄 → 釐清追問（可多輪）→ 資料狀態 → 補件清單 → 規則
    builder.add_edge("reconcile_bank_records", "plan_follow_up")
    builder.add_conditional_edges(
        "plan_follow_up",
        route_after_follow_up_planning,
        {
            "ask_follow_up": "ask_follow_up",
            "assess_data_readiness": "assess_data_readiness",
        },
    )
    builder.add_edge("ask_follow_up", "plan_follow_up")
    builder.add_edge("assess_data_readiness", "build_document_checklist")
    builder.add_edge("build_document_checklist", "evaluate_rules")
    builder.add_edge("evaluate_rules", "render_report")
    builder.add_edge("render_report", END)

    return builder.compile(checkpointer=checkpointer)
