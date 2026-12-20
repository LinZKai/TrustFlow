# TrustFlow 專用 Hermes Agent

Hermes 負責對話，並在每一輪決定要呼叫哪個 TrustFlow tool：推進申請，或查詢規範。
TrustFlow 這邊只提供 7 個業務 tool，不提供檔案、SQL 或 shell 能力。

```text
Docker Desktop 容器 ── Hermes（只有 mcp-trustflow toolset）
        │  Bearer token + X-TrustFlow-Session（模擬登入的客戶）
        ▼
Windows 主機 127.0.0.1:18790 ── python -m trust_agent.mcp_server
        │
        ▼
UnderwritingService / KnowledgeService → PostgreSQL
```

## 四層防護

| 層 | 設定位置 | 內容 |
|---|---|---|
| 1. 作業系統 | 兩份 Compose 設定 | 只掛載 named volume 與唯讀的設定檔及唯讀的 TrustFlow plugin；`cap_drop: ALL` 後只補回 s6 啟動與關機所需的 6 個權限；`no-new-privileges`、不對外開 port |
| 2. Hermes 能力 | `config.yaml` | `toolsets`（CLI）與 `platform_toolsets`（CLI、Telegram）都只保留 `mcp-trustflow`，並逐一停用內建能力；memory、背景 review 關閉 |
| 3. MCP 過濾 | `config.yaml` | `tools.include` 白名單列出 7 個 tool；`resources`、`prompts` 關閉 |
| 4. TrustFlow server | `trust_agent/mcp_server.py` | 只監聽 127.0.0.1；要求 32 字元以上的 Bearer token 與有效的客戶 session；檢查 Host header；案件只能由建立它的客戶存取 |

## 模擬登入

Agent 不在對話中詢問姓名或身分證字號。這裡模擬「客戶已從網銀登入，再開啟線上申貸對話」：
登入的客戶由 `TRUSTFLOW_CUSTOMER_SESSION` 決定，Hermes 會把它放進每個請求的
`X-TrustFlow-Session` header，模型在對話中碰不到這個值。

- 名單在 [`src/trust_agent/data/demo_customers.json`](../../src/trust_agent/data/demo_customers.json)，全部是虛構資料。
  `demo-c001`～`demo-c008` 各對應一種情境，例如收入與薪轉相符、不一致、紀錄過期、非本行客戶。
- 開案時，server 會把該客戶的模擬銀行紀錄存進案件，作為審核時的佐證；不會直接替申請人填答。
- `get_my_profile` 只回傳紀錄類型與日期，不含金額。
- 查詢或回答不屬於自己的案件，與案件不存在回傳相同錯誤，不透露案件是否存在。
- 真實系統中，session 會是網銀 SSO 簽發、可驗證的 token；這裡的 demo 值只用於展示。

**切換客戶**：終端機版要執行 `/exit`，改掉 `$env:TRUSTFLOW_CUSTOMER_SESSION`，再重新執行 `docker compose run`。Telegram 版可以直接在對話中切換，見下方。

啟動前在本機終端機設定環境變數。分享畫面時避開設定過程，請勿把金鑰、密碼或真實聊天紀錄放進 Git。

- 資料庫密碼只有 TrustFlow server 拿得到。
- 終端機版 Hermes 使用模型憑證和 MCP token。Telegram 版另需 Bot token、登入切換 token 和允許使用的帳號 ID。

## 啟動

**視窗 A：TrustFlow MCP server**

```powershell
$env:POSTGRES_PASSWORD = "你的本機密碼"
$env:MODEL_API_KEY = "..."; $env:MODEL_BASE_URL = "..."; $env:MODEL_NAME = "..."
$env:TRUSTFLOW_PERSISTENCE = "postgres"
$env:TRUSTFLOW_ANSWER_MODE = "llm"
$env:TRUSTFLOW_KNOWLEDGE_SEARCH = "enabled"
$env:TRUSTFLOW_MCP_TOKEN = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:TRUSTFLOW_MCP_TOKEN   # 複製這個值，視窗 B 會用到

python -m pip install -e ".[agent,rag]"
docker compose up -d --wait postgres
python -m trust_agent.knowledge.cli ingest data/knowledge
python -m trust_agent.mcp_server
```

**視窗 B：Hermes**

```powershell
$env:MODEL_API_KEY = "..."; $env:MODEL_BASE_URL = "..."; $env:MODEL_NAME = "..."
$env:TRUSTFLOW_MCP_TOKEN = "貼上視窗 A 的值"
$env:TRUSTFLOW_CUSTOMER_SESSION = "demo-c001"   # 要扮演的 demo 客戶
docker compose -f deploy/hermes/compose.yaml run --rm hermes
```

## Telegram（背景常駐，可隨時切換客戶）

Telegram 版使用獨立的 [compose.telegram.yaml](compose.telegram.yaml)，以 `hermes gateway run` 在背景執行。請先選好終端機版或 Telegram 版，兩者共用同一個 MCP server。

**切換客戶**：在 Telegram 輸入 `/customer demo-c002`，再輸入 `/new` 開始新對話。

`/customer` 的安全邊界：

- 它是 Hermes 的 slash command，由程式直接執行，不經過模型。模型沒有對應的 tool，所以申請人在對話中說「幫我切換成別人」不會有作用。
- 它呼叫 TrustFlow 的 `/demo/login` 端點。這個端點使用另一把 token（`TRUSTFLOW_DEMO_LOGIN_TOKEN`），不是 MCP tool，模型看不到也呼叫不到；沒有設定這把 token 時，端點不存在。
- 只有 `TELEGRAM_ALLOWED_USERS` 列出的 Telegram 帳號能使用 bot；沒有設定就無法啟動。
- 案件仍然只能由建立它的客戶存取，切換後看不到前一位客戶的案件。
- 這是演示用的模擬登入，不是正式的身分驗證。

**事前準備**：

1. 在 Telegram 找 `@BotFather`，輸入 `/newbot` 建立 bot，取得 bot token。
2. 找 `@userinfobot` 取得你自己的 Telegram user ID（一串數字）。

**視窗 A　啟用示範登入**

沿用上方視窗 A 的設定與知識庫匯入步驟，執行下列指令啟動 MCP server。若已先啟動，請先用 `Ctrl+C` 停止該程序。

```powershell
$env:TRUSTFLOW_DEMO_LOGIN_TOKEN = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:TRUSTFLOW_DEMO_LOGIN_TOKEN   # 複製這個值
python -m trust_agent.mcp_server
```

**視窗 B：啟動 Telegram 服務**（啟動完成後可以關掉這個視窗）

```powershell
$env:MODEL_API_KEY = "..."; $env:MODEL_BASE_URL = "..."; $env:MODEL_NAME = "..."
$env:TRUSTFLOW_MCP_TOKEN = "貼上視窗 A 的值"
$env:TRUSTFLOW_DEMO_LOGIN_TOKEN = "貼上視窗 A 的值"
$env:TELEGRAM_BOT_TOKEN = "BotFather 給的 token"
$env:TELEGRAM_ALLOWED_USERS = "你的 Telegram user ID"
docker compose -f deploy/hermes/compose.telegram.yaml up -d telegram
docker compose -f deploy/hermes/compose.telegram.yaml logs -f telegram   # 看到 Telegram 連線成功後按 Ctrl+C
```

停止 Telegram 服務可執行 `docker compose -f deploy/hermes/compose.telegram.yaml stop telegram`。

注意：

- 登入狀態只存在 MCP server 的記憶體裡。重啟視窗 A 之後，要重新輸入 `/customer`。
- 重啟 MCP server 後若 bot 一直回報連不到，在 Telegram 輸入 `/reload-mcp`，再輸入 `/new`。
- 容器的環境變數（包含 token）會保存在 Docker 的容器設定裡，`docker inspect` 看得到。要更換 token 時，重新執行上面的 `up -d`。

## 驗收清單

官方文件沒有明確寫出以下行為，請在第一次啟動時逐項確認：

1. **檢查工具清單。** 在 Hermes 終端機執行 `/tools list`，確認只出現七個 TrustFlow 工具。Telegram 版可在本機檢查 gateway 啟動紀錄，確認只啟用了 TrustFlow 的工具。
   - 如果出現 terminal、file、web 等內建工具，代表 `toolsets` 是附加在預設清單上，而不是取代它。這時要確認 `agent.disabled_toolsets` 有沒有生效。
2. **未知的 toolset 名稱不會讓啟動失敗。** 如果啟動時對 `disabled_toolsets` 的某個名稱報錯，把那個名稱刪掉即可。
3. **檢查主機連線。** MCP server 預設使用 `127.0.0.1:18790`。若連線失敗，確認 Docker Desktop 的 `host.docker.internal` 可以連到主機，且兩個視窗的 `TRUSTFLOW_MCP_PORT` 一致。
4. **容器看不到任何專案或主機檔案。** 用 `docker compose -f deploy/hermes/compose.yaml run --rm --entrypoint sh hermes -c "ls /opt/data; ls /mnt 2>&1"` 檢查，`/mnt` 應該不存在或是空的。
5. **設定檔是唯讀的。** 在 Hermes 裡要求它修改設定，應該會失敗。
6. **固定 image 版本。** `compose.yaml` 已固定為測試過的 digest。要升級時先 `docker pull nousresearch/hermes-agent:stable`，用 `docker image inspect nousresearch/hermes-agent:stable --format "{{index .RepoDigests 0}}"` 取得新 digest，跑過這份清單後再更新。

## 疑難排解

| 現象 | 原因 | 處理 |
|---|---|---|
| `waiting for provider` 或模型連線逾時 | 模型端點無法連線 | 確認主機與容器都能存取設定的模型端點。容器中的 `127.0.0.1` 指向容器本身 |
| `model is not allowed for this tenant` | 模型名稱不在允許清單內 | 視窗 A 和視窗 B 都要設定正確的 `MODEL_NAME` |
| `Gateway connection failed` | 前一次的服務尚未停止 | 檢查對應的 Compose 服務狀態，結束終端機版時使用 `/exit` |
| 重啟 MCP server 之後一直連不到 | Hermes 連續重連 5 次失敗後會暫停，之後每 300 秒才再試一次 | 等 server 完全啟動，再執行 `/reload-mcp`，然後用 `/new` 開新對話 |
| `the connection is closed` | 資料庫重啟，導致連線失效 | 已改用連線池，會自動恢復；仍然失敗時，重啟視窗 A |

**錄影前的建議順序**：先啟動 postgres，再啟動視窗 A 的 MCP server，最後啟動 Hermes。錄影過程中不要重啟 MCP server。

## 已知限制

- 容器可以連到任何外部網址，沒有做出口白名單。不過 Hermes 本身沒有 web 和 terminal 工具，模型也無法主動發出請求。
- 兩種服務各有獨立的 Docker volume 保存對話紀錄，僅使用虛構資料。
- Telegram 版同一時間只有一位登入客戶，切換對整個 bot 生效，不是每個聊天室各自獨立；只適合單人演示。
- Telegram 版的對話內容會經過 Telegram 的伺服器。demo 資料都是虛構的，但模型的回覆也會經過外部服務。
- 同一則回答重送到 `/messages` 時，若流程已前進，系統可能將它當成下一題的回答。
