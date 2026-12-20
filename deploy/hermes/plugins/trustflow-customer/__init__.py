"""TrustFlow demo 用的 Hermes plugin。

1. /customer：切換模擬的網銀登入客戶。這是 slash command，由 Hermes 直接執行，
   不經過模型；模型沒有對應的 tool，所以無法在對話中替申請人換身分。切換只對
   TrustFlow 的 demo 端點生效，該端點使用與 MCP 通路不同的 token。僅供演示，
   不是正式的身分驗證。
2. 重複回覆防護：地端模型偶爾在一則回覆中寫完後又重寫一次，兩份之間隔著連續
   空行。送出前偵測到這個特徵、且前後段高度相似時，只保留第一份。
"""

import difflib
import json
import os
import re
import urllib.error
import urllib.request

_CODE = re.compile(r"^[a-z0-9-]{1,40}$")
_USAGE = "用法：/customer demo-c001（切換後請輸入 /new 開始新對話）"
_TIMEOUT_SECONDS = 10


def _login_url() -> str:
    port = os.getenv("TRUSTFLOW_MCP_PORT", "18790")
    return f"http://host.docker.internal:{port}/demo/login"


def _handle(raw_args: str) -> str:
    code = (raw_args or "").strip().lower()
    if not _CODE.match(code):
        return _USAGE
    token = os.getenv("TRUSTFLOW_DEMO_LOGIN_TOKEN", "")
    if not token:
        return "此環境沒有啟用 demo 客戶切換。"
    request = urllib.request.Request(
        _login_url(),
        data=json.dumps({"session": code}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
            name = json.loads(response.read().decode("utf-8"))["display_name"]
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return f"找不到客戶代號 {code}。{_USAGE}"
        return f"切換失敗（HTTP {exc.code}），請確認 TrustFlow MCP server 的設定。"
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
        return "目前連不到 TrustFlow，請確認 MCP server 已啟動。"
    return f"已以「{name}」身分登入。請輸入 /new 開始新的對話。"


# 兩份回覆之間的分隔：連續 3 個以上換行（中間可夾空白）。
_SEGMENT_BREAK = re.compile(r"\n[ \t]*\n[ \t]*\n\s*")
_WHITESPACE = re.compile(r"\s+")
# 實測重複回覆的前後段相似度為 0.68～0.92；內容不同的段落遠低於此。
_DUPLICATE_SIMILARITY = 0.6


def drop_repeated_reply(text: str) -> str | None:
    """回覆被重寫成多份時只保留第一份；不是這種情況回傳 None（維持原文）。"""

    segments = [s.strip() for s in _SEGMENT_BREAK.split(text or "") if s.strip()]
    if len(segments) < 2:
        return None
    first = _WHITESPACE.sub("", segments[0])
    for segment in segments[1:]:
        ratio = difflib.SequenceMatcher(
            None, first, _WHITESPACE.sub("", segment)
        ).ratio()
        if ratio < _DUPLICATE_SIMILARITY:
            return None
    return segments[0]


def _transform_llm_output(response_text: str = "", **_: object) -> str | None:
    # 送出前同步執行；任何意外都維持原文，不能讓回覆被擋下。
    try:
        return drop_repeated_reply(response_text)
    except Exception:
        return None


def register(ctx) -> None:
    # hold_stream：先處理完再送出，申請人不會先看到重複的串流內容。
    ctx.register_hook(
        "transform_llm_output", _transform_llm_output, hold_stream=True
    )
    ctx.register_command(
        "customer",
        handler=_handle,
        description="Demo：切換模擬登入的客戶",
        args_hint="<客戶代號>",
    )
