"""模擬登入客戶名單。

真實系統中，客戶身分由網銀 SSO 簽發的 session 帶入；這裡以固定的 demo
session token 對應虛構客戶，讓 Agent 知道目前服務誰，而不是在對話中詢問
姓名或身分證字號。身分只由通路決定，模型無法在對話中更改。
"""

import json
from dataclasses import dataclass
from importlib import resources
from typing import Any, Mapping

from trust_agent.intake import APPLICATION_FIELDS
from trust_agent.state import BankRecord


RECORD_TYPE_LABELS = {
    "payroll_deposit": "本行薪資轉帳紀錄",
    "pension_deposit": "本行退休金撥款紀錄",
    "own_bank_loan": "本行既有貸款",
}


@dataclass(frozen=True)
class DemoCustomer:
    customer_id: str
    display_name: str
    is_existing_customer: bool
    bank_records: tuple[BankRecord, ...]


class CustomerDirectory:
    """session token → 客戶；載入時驗證資料，避免 demo 途中才發現格式錯誤。"""

    def __init__(self, customers: Mapping[str, DemoCustomer]) -> None:
        self._by_session = dict(customers)
        self._by_id = {c.customer_id: c for c in customers.values()}

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CustomerDirectory":
        customers: dict[str, DemoCustomer] = {}
        customer_ids: set[str] = set()
        for raw in payload["customers"]:
            token = raw["session_token"]
            customer_id = raw["customer_id"]
            if token in customers or customer_id in customer_ids:
                raise ValueError(f"重複的客戶或 session：{customer_id}")
            records = tuple(_parse_record(record) for record in raw["bank_records"])
            customers[token] = DemoCustomer(
                customer_id=customer_id,
                display_name=raw["display_name"],
                is_existing_customer=bool(raw["is_existing_customer"]),
                bank_records=records,
            )
            customer_ids.add(customer_id)
        return cls(customers)

    @classmethod
    def load_demo(cls) -> "CustomerDirectory":
        text = (
            resources.files("trust_agent")
            .joinpath("data/demo_customers.json")
            .read_text(encoding="utf-8")
        )
        return cls.from_payload(json.loads(text))

    def by_customer_id(self, customer_id: str | None) -> DemoCustomer | None:
        return self._by_id.get(customer_id) if customer_id else None

    def by_session(self, session_token: str | None) -> DemoCustomer | None:
        if not session_token:
            return None
        return self._by_session.get(session_token)


def _parse_record(raw: Mapping[str, Any]) -> BankRecord:
    if raw["record_type"] not in RECORD_TYPE_LABELS:
        raise ValueError(f"不支援的紀錄類型：{raw['record_type']}")
    unknown = set(raw["facts"]) - set(APPLICATION_FIELDS)
    if unknown:
        raise ValueError(f"紀錄含有不支援的欄位：{'、'.join(sorted(unknown))}")
    return {
        "record_id": raw["record_id"],
        "record_type": raw["record_type"],
        "observed_at": raw["observed_at"],
        "facts": dict(raw["facts"]),
    }
