# TrustFlow 技術與實作指南

[回到專案介紹](README.md) · [Hermes 與 Telegram](deploy/hermes/README.md)

先依 README 完成虛擬環境與套件安裝。以下指令使用 PowerShell，請在專案根目錄執行。每個新視窗都需要啟用虛擬環境，並設定該程序會用到的環境變數。Python 程式直接讀取環境變數，[.env.example](.env.example) 供查閱設定名稱。

## 在本機走完一筆申請

先試用 FastAPI 內建的互動頁面與行員後台。預設採用記憶體儲存與嚴格格式輸入，無需連接模型。後台會呈現整份案件資料，僅供本機操作，請使用虛構資料。

```powershell
python -m uvicorn trust_agent.api.app:app --host 127.0.0.1 --port 18791
```

1. 開啟 [API 互動頁面](http://127.0.0.1:18791/docs)，展開 `POST /v1/applications`，按 **Try it out**。貼入下方資料並按 **Execute**，從回應複製 `application_id`。
2. 展開 `POST /v1/applications/{application_id}/messages`，填入這個案件編號。先送出 `{"message":"55000"}`，等下一題出現再送出 `{"message":"12000"}`。
3. 回應狀態變成 `awaiting_human_review` 後，開啟[行員後台](http://127.0.0.1:18791/review)。從佇列點選剛才的案件，核對收入、每月還款、初步建議及補件清單。

```json
{
  "known_application": {
    "requested_amount": 200000,
    "term_months": 24,
    "loan_purpose": "進修",
    "income_source_type": "salaried",
    "employment_tenure_months": 18,
    "employer_name": "信任科技"
  }
}
```

同一案件可以用 `GET /v1/applications/{application_id}` 查看進度。若狀態為 `awaiting_system_retry`，可用 `POST /v1/applications/{application_id}/retry` 重試。記憶體模式下，重啟服務會清空案件，其他程序建立的案件也不會出現在此後台。

## 用自然語言進行訪談

使用相容 OpenAI API 且支援結構化輸出的聊天模型。示範採用 Qwen 27B。模型會收到輸入的訪談內容，請使用模擬情境。

```powershell
$env:MODEL_BASE_URL = Read-Host '模型 API 位址'
$env:MODEL_NAME = Read-Host '服務提供的模型名稱'
$env:MODEL_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host '模型金鑰' -AsSecureString)).Password
$env:MODEL_STRUCTURED_OUTPUT_METHOD = "function_calling"
python -m trust_agent.cli --scenario conversation --answer-mode llm
```

可先輸入「我想借 30 萬裝修，分 36 期」，觀察系統是否略過已提供的欄位。摘要出現時，試著把期數改成 24 期，再確認更新後的內容。CLI 方便觀察資料萃取與更正，影片中的模擬登入和跨工具對話則由 Hermes 處理。

| 想了解的機制 | 閱讀重點 |
| --- | --- |
| 一句話填入多欄 | [conversation.py](src/trust_agent/conversation.py) 要求模型提供候選值及原文，讓程式能核對擷取結果。 |
| 如何在下一輪接續 | [graph.py](src/trust_agent/graph.py) 定義 LangGraph 節點與分支。[service.py](src/trust_agent/service.py) 以案件識別碼查詢和恢復進度。 |
| 如何處理不同來源的說法 | [verification.py](src/trust_agent/verification.py) 保留申請人陳述與銀行紀錄。超過 183 天的紀錄標為過期，改問近期變動。 |
| 行員看到的內容 | [reporting.py](src/trust_agent/reporting.py) 整理依據及補件項目。[review.py](src/trust_agent/api/review.py) 依優先處理、一般、快速通道排列案件。 |

## 保存進度與查詢規範

使用 Docker Desktop 啟動專案的 [PostgreSQL 與 pgvector](compose.yaml)。第一次啟動時設定本機資料庫密碼，之後請沿用同一組密碼。

```powershell
$env:POSTGRES_PASSWORD = [System.Net.NetworkCredential]::new('', (Read-Host '本機資料庫密碼' -AsSecureString)).Password
docker compose up -d --wait postgres
python -m trust_agent.cli --scenario missing --persistence postgres --thread-id postgres-demo --exit-on-interrupt
python -m trust_agent.cli --persistence postgres --continue-thread postgres-demo
```

第一個 CLI 指令會在等待回答時結束，第二個指令會從同一個 checkpoint 接續。若要重新示範，請為兩個指令換上同一個新識別碼。

規範查詢需要額外的套件。初次匯入會下載 `google/embeddinggemma-2`，把[規範段落](data/knowledge)轉成 768 維向量並寫入資料庫。匯入與搜尋要使用相同的模型版本，可將 `EMBEDDING_MODEL_REVISION` 固定為匯入時的版本。

```powershell
python -m pip install -e ".[dev,agent,rag]"
python -m trust_agent.knowledge.cli ingest data/knowledge
$env:TRUSTFLOW_PERSISTENCE = "postgres"
$env:TRUSTFLOW_KNOWLEDGE_SEARCH = "enabled"
$env:TRUSTFLOW_ANSWER_MODE = "llm"
python -m uvicorn trust_agent.api.app:app --host 127.0.0.1 --port 18791
```

啟動前，請先完成上節的模型設定並停止原本占用相同連接埠的服務。可在 API 互動頁面向 `POST /v1/policy/search` 送出 `{"query":"提前清償需要付違約金嗎？","top_k":5}`。若找不到達到 `KNOWLEDGE_MIN_SCORE` 的段落，檢索結果會標示 `insufficient_evidence`。預設門檻為 0.73，換模型或文件後應重新評估。

## 重現 Telegram 示範

按照 [Hermes 設定指南](deploy/hermes/README.md) 啟動 MCP server 與 Telegram 服務，讓 MCP 和行員後台使用同一個 PostgreSQL 資料庫。Telegram 服務使用 [compose.telegram.yaml](deploy/hermes/compose.telegram.yaml)。

在 Telegram 依序輸入 `/customer demo-c002`、`/new`，再按 README 的裝修貸款情境開始。可在訪談中途詢問提前還款規範，觀察助手能否接回上一題。提交後，在行員後台查閱兩筆收入來源與追問紀錄。[模擬客戶資料](src/trust_agent/data/demo_customers.json)有固定觀測日期，日後重跑時，過期規則可能改變追問內容。

## 重跑評估

[評估資料集](src/trust_agent/evaluation/datasets)包含輸入和預期結果。下列指令依序檢查固定流程、模型萃取、Agent 行為及規範檢索。後三項需要對應服務，模型呼叫可能產生費用。

```powershell
python -m trust_agent.evaluation.cli --suite workflow
python -m trust_agent.evaluation.cli --suite extraction --output evaluation/results/extraction.json
python -m trust_agent.evaluation.cli --suite agent --output evaluation/results/agent.json
python -m trust_agent.evaluation.cli --suite retrieval --output evaluation/results/retrieval.json
```

`agent` 涵蓋追問品質（`follow-up`）、工具選擇（`routing`）與多輪申請（`intake`）。可先用 `--suite intake --limit 2` 試跑兩筆。完整報告留在本機，公開的[逐案統計](evaluation/intake-2026-11-23.csv)只保留案例代號與題數。

統計時，將每案的補問欄位、澄清和追問相加，得到實際提問數，再與逐欄詢問的題數相比。十筆案例合計少問的比例為 `(81 - 38) / 81 ≈ 53.1%`。模型版本與回答內容會影響重跑結果。
