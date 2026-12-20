from copy import deepcopy

from trust_agent.scenarios import SCENARIOS
from trust_agent.evidence import assess_data_readiness, initialize_field_evidence
from trust_agent.questions import required_fields_for_application


def test_all_verified_fields_are_ready_for_policy_evaluation() -> None:
    state = deepcopy(SCENARIOS["pass"])
    state["field_evidence"] = {
        field_name: {
            "source": "document_verified",
            "verification_status": "verified",
            "observed_at": "2026-10-31",
            "evidence_ids": [f"DOC-{field_name}"],
        }
        for field_name in required_fields_for_application(state["application"])
    }

    result = assess_data_readiness(state)

    assert result["assessment"] == {
        "data_readiness": "verified",
        "fields_requiring_verification": [],
    }
    assert result["case_stage"] == "assessing"


def test_conflicting_field_requires_attention() -> None:
    state = deepcopy(SCENARIOS["pass"])
    state.update(initialize_field_evidence(state))
    state["field_evidence"]["monthly_income"] = {
        "source": "bank_record",
        "verification_status": "conflicting",
        "observed_at": "2026-10-31",
        "evidence_ids": ["BANK-INCOME-001"],
    }

    result = assess_data_readiness(state)

    assert result["assessment"]["data_readiness"] == "attention_required"
    assert "monthly_income" in result["assessment"][
        "fields_requiring_verification"
    ]
