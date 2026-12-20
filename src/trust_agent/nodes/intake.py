from langgraph.types import interrupt

from trust_agent.answer_normalizers import AnswerNormalizationError, AnswerNormalizer
from trust_agent.conversation import (
    ConversationExtractionError,
    ConversationExtractionResult,
    ConversationExtractor,
)
from trust_agent.evidence import customer_declared_evidence
from trust_agent.intake import (
    APPLICATION_FIELDS,
    FIELD_LABELS,
    REQUIRED_FIELDS,
    format_application_value,
)
from trust_agent.questions import (
    plan_next_question,
    required_fields_for_application,
)
from trust_agent.state import (
    ApplicationData,
    ApplicationField,
    UnderwritingState,
)


CONFIRMATION_WORDS = {
    "yes",
    "y",
    "ok",
    "confirm",
    "確認",
    "正確",
    "沒問題",
    "資料正確",
}

# 連續釐清的上限，避免模型反覆提出待釐清事項造成無法結束的對話。
MAX_DRAFT_CLARIFICATIONS = 2

CONDITIONAL_FIELDS: frozenset[ApplicationField] = frozenset(
    set(APPLICATION_FIELDS) - set(REQUIRED_FIELDS)
)


def _irrelevant_conditional_fields(
    application: ApplicationData,
) -> set[ApplicationField]:
    """回傳不適用於目前主要收入來源的條件欄位。"""

    if application.get("income_source_type") is None:
        return set()
    required_fields = set(required_fields_for_application(application))
    return CONDITIONAL_FIELDS - required_fields


def _find_pending_user_turn(state: UnderwritingState) -> dict | None:
    conversation = state.get("conversation", {})
    pending_turn_id = conversation.get("pending_turn_id")
    return next(
        (
            turn
            for turn in conversation.get("turns", [])
            if turn["turn_id"] == pending_turn_id and turn["role"] == "user"
        ),
        None,
    )


def _answer_for_asked_field(
    answer_normalizer: AnswerNormalizer | None,
    question: dict | None,
    message: str,
    turn_id: str,
    updates: list,
) -> list:
    """萃取沒有填到系統正在問的欄位時，改用單欄位正規化器解讀這則回答。

    避免模型把回答歸到相近欄位（例如經營期間 vs. 工作年資）而重複問同一題。
    """

    if answer_normalizer is None or question is None:
        return updates
    target = question["target_field"]
    if any(update["field_name"] == target for update in updates):
        return updates
    try:
        value = answer_normalizer.normalize(target, message)
    except (ValueError, AnswerNormalizationError):
        return updates  # 仍無法判斷時照常重問
    return [
        *updates,
        {"field_name": target, "value": value, "source_quote": message, "turn_id": turn_id},
    ]


def _clarifications_to_keep(
    result: ConversationExtractionResult,
    asked_field: ApplicationField | None,
    draft_fields: dict,
) -> list[str]:
    """由程式判斷「模糊」與「缺漏」，不依賴模型遵守提示。

    保留：與欄位無關、正是剛問的欄位（回答模糊），或欄位已有值（前後矛盾）。
    其餘是尚未提供的欄位，交給固定欄位問題詢問，問法也比較自然。
    """

    kept = []
    for index, warning in enumerate(result.warnings):
        field_name = (
            result.warning_fields[index] if index < len(result.warning_fields) else None
        )
        if field_name is None or field_name == asked_field or field_name in draft_fields:
            kept.append(warning)
    return kept


def create_update_draft_from_conversation_node(
    application_extractor: ConversationExtractor | None,
    answer_normalizer: AnswerNormalizer | None = None,
):
    """萃取、驗證並合併最新對話，不保存中間候選 State。"""

    def update_draft_from_conversation(state: UnderwritingState) -> dict:
        pending_turn = _find_pending_user_turn(state)
        if pending_turn is None:
            return {
                "workflow_error": {
                    "category": "conversation_extraction",
                    "message": "找不到待處理的申請對話",
                    "retryable": False,
                }
            }
        if application_extractor is None:
            raise RuntimeError("對話式申請需要設定 ConversationExtractor")

        existing_draft = state.get("draft") or {"fields": {}, "warnings": []}
        # 草稿仍有 warnings 代表這則訊息是在回覆釐清問題。
        pending_notes = existing_draft["warnings"]
        extract_args = (
            pending_turn["content"],
            pending_turn["turn_id"],
            state.get("interview", {}).get("current_question"),
        )
        try:
            result = (
                application_extractor.extract(
                    *extract_args, clarification_notes=pending_notes
                )
                if pending_notes
                else application_extractor.extract(*extract_args)
            )
        except ConversationExtractionError as exc:
            return {
                "workflow_error": {
                    "category": "conversation_extraction",
                    "message": str(exc),
                    "retryable": True,
                }
            }

        draft_fields = dict(existing_draft["fields"])
        for field_name in APPLICATION_FIELDS:
            value = state["application"].get(field_name)
            if value is not None and value != "" and field_name not in draft_fields:
                draft_fields[field_name] = {
                    "value": value,
                    "turn_id": None,
                    "source_quote": None,
                }

        asked_question = state.get("interview", {}).get("current_question")
        warnings = _clarifications_to_keep(
            result,
            asked_question["target_field"] if asked_question else None,
            draft_fields,
        )
        # 萃取器已標示需要釐清時尊重其判斷，不讓正規化器替模糊回答挑一個值。
        updates = result.updates if warnings else _answer_for_asked_field(
            answer_normalizer,
            asked_question,
            pending_turn["content"],
            pending_turn["turn_id"],
            result.updates,
        )
        for update in updates:
            draft_fields[update["field_name"]] = {
                "value": update["value"],
                "turn_id": update["turn_id"],
                "source_quote": update["source_quote"],
            }

        draft_application: ApplicationData = dict(state["application"])
        for field_name, draft_field in draft_fields.items():
            draft_application[field_name] = draft_field["value"]
        for field_name in _irrelevant_conditional_fields(draft_application):
            draft_fields.pop(field_name, None)

        rounds = existing_draft.get("clarification_rounds", 0) + 1 if pending_notes else 0
        if warnings and rounds >= MAX_DRAFT_CLARIFICATIONS:
            # 不再追問釐清：未確定的值沒有寫入草稿，會由固定欄位問題逐一詢問。
            warnings = []

        conversation = dict(state.get("conversation", {}))
        conversation["pending_turn_id"] = None
        return {
            "draft": {
                "fields": draft_fields,
                "warnings": warnings,
                "clarification_rounds": rounds,
            },
            "conversation": conversation,
            "interview": {
                "current_question": None,
                "pending_answer": None,
                "pending_answer_turn_id": None,
            },
            "case_stage": "collecting_draft",
            "workflow_error": None,
        }

    return update_draft_from_conversation


def retry_conversation_extraction(state: UnderwritingState) -> dict:
    """保留原始對話，待模型恢復後重試同一回合。"""

    error = state.get("workflow_error")
    if error is None or not error["retryable"]:
        raise RuntimeError("對話內容無法重試")
    interrupt(
        {
            "type": "model_retry",
            "application_id": state["application_id"],
            "error": error["message"],
            "question": "模型服務暫時無法整理申請內容。確認服務狀態後，按 Enter 重試。",
        }
    )
    return {"workflow_error": None}


def evaluate_intake_status(state: UnderwritingState) -> dict:
    """先處理模糊與缺漏；資料完整時才進入最終確認。"""

    draft = state.get("draft") or {"fields": {}, "warnings": []}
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
    if draft["warnings"]:
        interview["current_question"] = None
        return {
            "interview": interview,
            "case_stage": "collecting_draft",
        }

    draft_application = dict(state["application"])
    for field_name, draft_field in draft["fields"].items():
        draft_application[field_name] = draft_field["value"]
    interview["current_question"] = plan_next_question(draft_application)
    return {
        "interview": interview,
        "case_stage": (
            "collecting_draft"
            if interview["current_question"] is not None
            else "awaiting_confirmation"
        ),
    }


def _interrupt_for_draft(
    state: UnderwritingState,
    payload: dict,
    assistant_content: str,
) -> dict:
    answer = str(interrupt(payload))
    conversation = dict(
        state.get("conversation", {"turns": [], "pending_turn_id": None})
    )
    turns = list(conversation.get("turns", []))
    assistant_turn = {
        "turn_id": f"turn-{len(turns) + 1}",
        "role": "assistant",
        "content": assistant_content,
    }
    current_question = state.get("interview", {}).get("current_question")
    if current_question is not None:
        assistant_turn["question_code"] = current_question["code"]
        assistant_turn["target_field"] = current_question["target_field"]
    turns.append(assistant_turn)
    answer_turn_id = f"turn-{len(turns) + 1}"
    turns.append(
        {
            "turn_id": answer_turn_id,
            "role": "user",
            "content": answer,
        }
    )
    conversation.update(
        {
            "turns": turns,
            "pending_turn_id": answer_turn_id,
        }
    )
    return {
        "conversation": conversation,
        "case_stage": "collecting_draft",
    }


def ask_draft_question(state: UnderwritingState) -> dict:
    """針對草稿缺漏提問；回答仍以多欄位對話方式萃取。"""

    question = state.get("interview", {}).get("current_question")
    if question is None:
        raise RuntimeError("目前沒有草稿問題")
    payload = {
        **question,
        "type": "draft_field_question",
        "application_id": state["application_id"],
        "field": question["target_field"],
    }
    return _interrupt_for_draft(state, payload, question["question"])


def ask_draft_clarification(state: UnderwritingState) -> dict:
    """模型無法安全建立單一值時，要求申請人補充說明。"""

    draft = state.get("draft") or {"fields": {}, "warnings": []}
    question = "需要再確認以下內容：\n" + "\n".join(
        f"- {warning}" for warning in draft["warnings"]
    )
    payload = {
        "type": "draft_clarification",
        "application_id": state["application_id"],
        "question": question,
        "warnings": draft["warnings"],
    }
    return _interrupt_for_draft(state, payload, question)


def confirm_draft_application(state: UnderwritingState) -> dict:
    """顯示草稿摘要；確認後才寫入唯一的正式 application。"""

    draft = state.get("draft") or {"fields": {}, "warnings": []}
    draft_fields = draft["fields"]
    summary_fields = [
        {
            "field": field_name,
            "label": FIELD_LABELS[field_name],
            "value": format_application_value(
                field_name,
                draft_fields[field_name]["value"],
            ),
        }
        for field_name in APPLICATION_FIELDS
        if field_name in draft_fields
    ]
    question_lines = [
        "請確認目前整理出的申請資料：",
        *[
            f"- {item['label']}：{item['value']}"
            for item in summary_fields
        ],
    ]
    if draft["warnings"]:
        question_lines.extend(
            [
                "",
                "尚待釐清：",
                *[f"- {warning}" for warning in draft["warnings"]],
            ]
        )
    question_lines.extend(
        [
            "",
            "資料正確請輸入「確認」；若需修改，請直接說明正確內容。",
        ]
    )

    answer = str(
        interrupt(
            {
                "type": "application_confirmation",
                "application_id": state["application_id"],
                "question": "\n".join(question_lines),
                "fields": summary_fields,
                "warnings": draft["warnings"],
            }
        )
    ).strip()

    conversation = dict(
        state.get("conversation", {"turns": [], "pending_turn_id": None})
    )
    turns = list(conversation.get("turns", []))
    turns.append(
        {
            "turn_id": f"turn-{len(turns) + 1}",
            "role": "assistant",
            "content": "\n".join(question_lines),
        }
    )
    answer_turn_id = f"turn-{len(turns) + 1}"
    turns.append(
        {
            "turn_id": answer_turn_id,
            "role": "user",
            "content": answer,
        }
    )
    conversation["turns"] = turns

    if answer.lower() in CONFIRMATION_WORDS:
        application: ApplicationData = dict(state["application"])
        field_evidence = dict(state.get("field_evidence", {}))
        for field_name, draft_field in draft_fields.items():
            application[field_name] = draft_field["value"]
            evidence_ids = (
                [f"conversation:{draft_field['turn_id']}"]
                if draft_field["turn_id"]
                else []
            )
            field_evidence[field_name] = customer_declared_evidence(
                evidence_ids
            )
        for field_name in _irrelevant_conditional_fields(application):
            application.pop(field_name, None)
            field_evidence.pop(field_name, None)
        conversation["pending_turn_id"] = None
        return {
            "application": application,
            "conversation": conversation,
            "draft": None,
            "field_evidence": field_evidence,
            "case_stage": "collecting_missing_fields",
        }

    conversation["pending_turn_id"] = answer_turn_id
    return {
        "conversation": conversation,
        "case_stage": "collecting_draft",
    }
