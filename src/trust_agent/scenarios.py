from trust_agent.state import UnderwritingState


SCENARIOS: dict[str, UnderwritingState] = {
    "pass": {
        "application_id": "APP-2026-0001",
        "case_stage": "collecting_missing_fields",
        "application": {
            "requested_amount": 300_000,
            "term_months": 36,
            "loan_purpose": "居家修繕",
            "income_source_type": "salaried",
            "employment_tenure_months": 24,
            "monthly_income": 55_000,
            "monthly_debt_payment": 12_000,
            "employer_name": "信任科技",
        },
    },
    "missing": {
        "application_id": "APP-2026-0002",
        "case_stage": "collecting_missing_fields",
        "application": {
            "requested_amount": 200_000,
            "term_months": 24,
            "loan_purpose": "進修",
            "income_source_type": "salaried",
            "employment_tenure_months": 18,
            "monthly_income": None,
            "monthly_debt_payment": None,
            "employer_name": "信任科技",
        },
    },
    "decline": {
        "application_id": "APP-2026-0003",
        "case_stage": "collecting_missing_fields",
        "application": {
            "requested_amount": 650_000,
            "term_months": 48,
            "loan_purpose": "資金周轉",
            "income_source_type": "self_employed",
            "employment_tenure_months": 12,
            "monthly_income": 42_000,
            "monthly_debt_payment": 24_000,
            "business_scope": "餐飲服務",
            "business_operating_months": 12,
        },
    },
    "adaptive": {
        "application_id": "APP-2026-0004",
        "case_stage": "collecting_missing_fields",
        "application": {
            "requested_amount": 180_000,
            "term_months": 24,
            "loan_purpose": "設備採購",
            "income_source_type": None,
            "employment_tenure_months": 20,
            "monthly_income": 60_000,
            "monthly_debt_payment": 8_000,
        },
    },
    "conversation": {
        "application_id": "APP-2026-0005",
        "case_stage": "collecting_draft",
        "application": {
            "requested_amount": None,
            "term_months": None,
            "loan_purpose": None,
            "income_source_type": None,
            "employment_tenure_months": None,
            "monthly_income": None,
            "monthly_debt_payment": None,
        },
    },
}
