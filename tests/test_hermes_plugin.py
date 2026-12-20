"""deploy/hermes 的 TrustFlow plugin：不依賴 Hermes，直接載入模組測試純函式。"""

import importlib.util
from pathlib import Path


PLUGIN_PATH = (
    Path(__file__).resolve().parents[1]
    / "deploy/hermes/plugins/trustflow-customer/__init__.py"
)
_spec = importlib.util.spec_from_file_location("trustflow_customer_plugin", PLUGIN_PATH)
plugin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plugin)


def test_keeps_first_copy_of_a_rewritten_reply() -> None:
    # 實際觀察到的重複回覆：兩份之間隔著連續空行。
    reply = (
        "好的。下一個問題：\n\n請問你目前的平均月收入是多少元？"
        "\n\n\n"
        "收到。接下來請告訴我：\n\n你目前的平均月收入是多少元？"
    )

    assert plugin.drop_repeated_reply(reply) == (
        "好的。下一個問題：\n\n請問你目前的平均月收入是多少元？"
    )


def test_keeps_first_copy_of_a_paraphrased_greeting() -> None:
    first = (
        "陳小姐你好，我是 TrustFlow 線上信貸預審的對話助理。\n\n"
        "看到你是本行的既有客戶，系統裡有你的薪資轉帳紀錄，這些在審核時會作為佐證。\n\n"
        "你想先從哪一項開始？"
    )
    second = (
        "陳小姐你好，我是 TrustFlow 線上信貸預審的對話助理，很高興為你服務。\n\n"
        "我注意到你是本行既有客戶，系統裡已有薪資轉帳紀錄，之後審核時會作為佐證。\n\n"
        "告訴我你想從哪一項開始就好。"
    )

    assert plugin.drop_repeated_reply(f"{first}\n\n\n{second}") == first


def test_leaves_normal_replies_unchanged() -> None:
    single = "好的。下一個問題：\n\n請問這筆資金的主要用途是什麼？"
    different_sections = (
        "申請已送出，審核人員會再與您聯繫。"
        "\n\n\n"
        "請準備以下文件：\n- 最近三個月薪資單\n- 身分證正反面影本"
    )

    assert plugin.drop_repeated_reply(single) is None
    assert plugin.drop_repeated_reply(different_sections) is None
    assert plugin.drop_repeated_reply("") is None


def test_hook_never_blocks_a_reply() -> None:
    assert plugin._transform_llm_output(response_text=None) is None
    assert plugin._transform_llm_output(response_text="一般回覆", platform="telegram") is None


def test_customer_command_validates_the_code_before_calling_trustflow(
    monkeypatch,
) -> None:
    monkeypatch.delenv("TRUSTFLOW_DEMO_LOGIN_TOKEN", raising=False)

    assert "用法" in plugin._handle("")
    assert "用法" in plugin._handle("../etc/passwd")
    assert "沒有啟用" in plugin._handle("demo-c001")
