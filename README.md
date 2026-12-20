# TrustFlow｜AI 貸款徵審訪談助手

《生成式 AI：文字與圖像生成的原理與實務》期末專案

TrustFlow 協助申請人透過 Telegram 完成貸款訪談，並將對話整理成行員可以核對的案件摘要。申請人可以用日常語言說明貸款需求，系統會根據已提供的資料接著提問，並在申請人確認內容後，比對模擬銀行紀錄、整理待確認事項和補件清單。

[本機啟動](#本機啟動) · [操作範例](#操作範例) · [模型與系統設計](#模型與系統設計) · [評估結果](#評估結果) · [技術指南](DEVELOPMENT.md)

## 專案發想

貸款申請表通常會詢問職業、任職單位和月收入。對自營業者或接案工作者來說，收入可能隨季節變動，也可能來自多個來源。行員需要透過訪談釐清細節，再把申請表、口頭說明和銀行紀錄放在一起核對。

我想了解，生成式 AI 能不能在這段流程中減少重複詢問，同時保留每筆資料的出處，讓行員看得出哪些資訊已經確認、哪些仍需要補充。專案使用虛構客戶、模擬銀行紀錄與示範規則，最後的核貸判斷由行員負責。

## 本機啟動

### 1. 在終端機完成一筆申請

需要 Python 3.11 以上版本。以下以 Windows PowerShell 為例，安裝完套件後即可離線試跑，不需要模型金鑰、Telegram 或資料庫。

```powershell
git clone https://github.com/LinZKai/TrustFlow.git
cd TrustFlow
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,agent]"
python -m trust_agent.cli --scenario missing
```

如果是下載 ZIP，解壓縮後進入包含 `pyproject.toml` 的目錄，從建立虛擬環境開始執行。macOS 或 Linux 可用 `python3 -m venv .venv` 建立環境，並用 `source .venv/bin/activate` 啟用。

這是一筆已填好部分欄位的進修貸款。依序輸入 `55000` 和 `12000`，分別代表平均月收入與每月還款金額。完成後，終端機會列出初步建議、分流原因與補件清單。

| 其他情境 | 指令 |
| --- | --- |
| 資料齊全，直接產生報告 | `python -m trust_agent.cli --scenario pass` |
| 依收入類型改變後續問題 | `python -m trust_agent.cli --scenario adaptive` |
| 查看未符合示範規則的原因 | `python -m trust_agent.cli --scenario decline` |

### 2. 查看行員後台

在同一個虛擬環境中啟動 FastAPI。

```powershell
python -m uvicorn trust_agent.api.app:app --host 127.0.0.1 --port 18791
```

開啟 [API 互動頁面](http://127.0.0.1:18791/docs)，依照[範例資料與操作步驟](DEVELOPMENT.md)建立一筆案件，再到[行員後台](http://127.0.0.1:18791/review)查閱結果。預設使用記憶體儲存，前一步在終端機建立的案件只保留在該程序中。

### 3. 體驗自然語言訪談

依[技術指南](DEVELOPMENT.md)設定支援結構化輸出的模型後，可在終端機試用口語輸入與摘要更正。

```powershell
python -m trust_agent.cli --scenario conversation --answer-mode llm
```

要重現下方的 Telegram 情境，請依序設定 PostgreSQL、匯入規範文件，再依 [Hermes 與 Telegram 設定指南](deploy/hermes/README.md)啟動服務。請使用虛構資料，並將金鑰留在本機環境變數中。

## 操作範例

> 我想申請貸款，想借 30 萬元裝修房子，分 36 期。

陳小姐已在第一句話裡交代金額、用途與期數，助手接著詢問收入來源。談到每月債務時，她先問「提前還款要付違約金嗎？」助手查詢規範並附上文件來源，再接續原本的問題。

確認申請摘要後，系統比對出她填的月收入是 8 萬元，模擬薪轉紀錄則是 5 萬 2 千元。助手請她說明收入組成，得知她還有金額不固定的接案收入。

| 申請人端 · Telegram 訪談 | 行員端 · 案件覆核 |
| --- | --- |
| ![Telegram 訪談中，陳小姐說明接案收入每月約兩三萬元，金額不固定](assets/demo/income-interview.png) | ![行員後台並列自述收入、薪轉紀錄、訪談原文與 AI 摘要](assets/demo/review-evidence.png) |

行員可以看到兩筆金額各自的來源，以及陳小姐對接案收入的原始說明。系統保留「每個月大概兩三萬，不固定」的描述，讓行員後續核對證明文件。陳小姐則能在對話中查看申請進度與補件提醒。

## 模型與系統設計

| 工作 | 實作方式 |
| --- | --- |
| 從回答整理欄位 | 示範使用 Qwen 27B 搭配 Structured Output，擷取候選值和對應原文，再由 Python 檢查型別、單位及數值。[欄位萃取與提示詞](src/trust_agent/conversation.py) |
| 決定下一題 | LangGraph 保存訪談進度。程式依職業、資料缺漏和比對結果決定追問主題，語言模型負責組織問句。[流程定義](src/trust_agent/graph.py) · [追問提示詞](src/trust_agent/follow_up.py) |
| 查詢規範 | Hermes 依對話內容選用 MCP 工具。查詢時使用 EmbeddingGemma 2 將文字轉成向量，再從 PostgreSQL 的 pgvector 索引找出相關段落。[工具定義](src/trust_agent/mcp_server.py) · [規範文件](data/knowledge) |
| 整理案件 | 程式比對各欄位的來源，列出資料差異、初步建議與補件理由，行員可以回查訪談原文。[比對邏輯](src/trust_agent/verification.py) · [報告](src/trust_agent/reporting.py) · [後台](src/trust_agent/api/static/review.html) |

### 訪談流程的調整

測試自營業者情境時，申請人已經說「開店四年了」，模型有時只填入經營期間，下一輪又問工作年資。我調整了欄位萃取提示詞，讓模型找出同一句話能支持的多個欄位，再由程式檢查還缺哪些資料。

另一個考量是追問方式。若問句直接提到銀行掌握的金額，可能會影響申請人的回答。因此程式先選定要釐清的主題，再讓模型根據申請人的陳述組織問句。每一項最多追問兩次，補充說明與原始紀錄分開保存。

## 評估結果

在 2026 年 11 月 23 日測試的[十筆模擬申請](src/trust_agent/evaluation/datasets/intake_cases.jsonl)中，若每個欄位都問一次，共需 81 題。依照申請人已提供的內容動態提問，合計問了 38 題，**這組案例共少問 43 題（53.1%）**。兩種計算方式都不包含最後的摘要確認。[逐案統計 CSV](evaluation/intake-2026-11-23.csv) 列出各案的欄位數、補問、澄清與追問次數。

開場資訊最少的兩筆案例平均各問了 8.5 題，比逐欄詢問的 8 題多了半題。遇到模糊回答時，系統需要多問一輪才能確認內容。這次評估衡量的是提問次數，實際審查工時仍需另外量測。

| 評估項目 | 結果 |
| --- | --- |
| 多輪申請與資料比對 | 10 筆均完成申請，決策欄位與待釐清事項符合預期 |
| 追問用詞與資訊揭露 | 16／16 通過檢查 |
| 模擬 Hermes 單步選擇工具與參數 | 23／23 通過檢查 |
| 規範檢索 | 14 題的正確段落都進入前五名，另外 5 題都判為依據不足 |

可從[測試案例](src/trust_agent/evaluation/datasets)查看輸入與預期結果。下列指令可在本機執行程式測試與固定流程評估。模型及檢索實驗的設定見[技術指南](DEVELOPMENT.md)。

```powershell
python -m pytest
python -m trust_agent.evaluation.cli --suite workflow
```

## 資料與生成式 AI 協作

[八位模擬客戶](src/trust_agent/data/demo_customers.json)的稱謂、收入與任職紀錄均為虛構。規範知識庫整理自公開文件，各篇附有資料來源。

我負責定義訪談需求、決定模型與程式的分工、設計測試情境並核對結果。開發過程中使用 Codex 和 Claude 協助比較技術方案、撰寫程式與測試。示範影片使用 ElevenLabs 合成旁白，並由 Codex 協助剪輯與校對字幕。
