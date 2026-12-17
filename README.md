# Jev × AFlow

測量 Jev 在工作流執行時能省下多少推論成本，以及對正確率的影響。先用固定候選隔離決策品質，再讓 AFlow 搜尋哪些題目需要呼叫 Jev。所有組別都用相同的 LLM 改寫 Python 工作流。

## 開始

在 repo 根目錄執行。需要 Linux 或 WSL2、uv、Python 3.12 以上，以及允許 user namespace 的 Bubblewrap (`bwrap`)。Ubuntu 或 Debian 可用 `sudo apt install bubblewrap` 安裝。依賴由 `uv.lock` 鎖定。

```bash
uv sync --locked
uv run pytest -q
uv run jev-aflow check
```

測試使用模擬模型和本機 HTTP 端點。`check` 檢查隔離環境、資料、金鑰設定和 client 初始化，不會向供應商發送推論請求。初次缺少資料時會下載 AFlow 資料檔並核對 SHA-256。

模型與每百萬 token 的美元單價在 [.nooa/llm_config.yaml](.nooa/llm_config.yaml)。在環境設定 `OPENCODE_API_KEY` 和 `JEV_API_KEY`，或以本機 `.nooa/secrets.yaml` 的 `env` 對應這兩個名稱。A 組單獨搜尋只用前者。本機若使用金鑰檔連結，修改前先用 `ls -l .nooa` 確認目標。金鑰、資料、實驗輸出均由 Git 忽略。

## 第一次實驗

**下面的 fixed、search 和 test 指令會使用付費模型。** 建議先用五題測試。用不同的 `--run` 隔開小規模檢查和正式結果。

```bash
uv run jev-aflow fixed gsm8k --limit 5 --concurrency 2 --run runs/smoke
uv run jev-aflow search gsm8k --limit 5 --rounds 1 --repeats 1 --arms a d --run runs/smoke
```

確認報表後再跑完整驗證。以下三步各自獨立，第三步只在確定搜尋策略後做。固定實驗不會自動啟動搜尋，搜尋也不會自動使用測試集。

```bash
uv run jev-aflow fixed gsm8k --run runs/main
uv run jev-aflow search gsm8k --arms a b c d --run runs/main
uv run jev-aflow test gsm8k --arms a b c d --run runs/main
uv run jev-aflow report gsm8k --run runs/main
```

單獨加入 E 組可執行 `uv run jev-aflow search gsm8k --arms e --run runs/main`。多個種子可在 fixed、search、test 加上 `--seeds 0 1 2 3 4`。種子控制候選順序、父節點和失敗例的抽樣。遠端模型輸出可能隨執行而變。預設並行四題，遇到限流可降為 `--concurrency 1`。

## 實驗一　固定工作流

每個問題各產生三份候選，依序為直接解答、替代解法、帶有額外檢查指令的獨立解答。數學題的替代解法用 Programmer，QA 用 AnswerGenerate，程式題用另一個演算法提示。各選擇器收到同一批、同一順序的候選。固定實驗的 ScEnsemble 與 JevSelect 都能讀題，搜尋時保留 AFlow 在 QA 的 ScEnsemble 只使用候選的介面。Jev 只收到公開問題與當下可見的解答。

| 報表方法 | 採用的決策 |
|---|---|
| direct / alternative / third | 各個單一解法 |
| rule_gate | 直接解答格式不合格才換替代解法 |
| jev_gate | JevGate 判斷可接受的機率至少為 0.5 才保留直接解答，否則換替代解法 |
| majority | 多數決，同票取打亂後最先出現者 |
| sc_ensemble / sc_skip_agreement | LLM 選擇器，以及全體答案一致便省略選擇器的版本 |
| jev_select | 從三份答案中選一份，相同答案直接回傳 |
| gate_select | Gate 拒絕後才增加兩個候選並使用 Select |
| jev_route | 僅根據題目選擇直接或替代解法 |

GSM8K 以評分器擷取的最後數字比較答案，其餘資料集以去除首尾空白的文字比較。預設每題一遍。用 `--repeats 5` 可重複五遍。若要對凍結的固定策略做最終比較，明確加上 `--split test`。

`fixed` 為了比較，會實際產生所有分支。各策略的成本、token 與串行延遲由它使用的步驟回放估算。整次執行收到的用量在 `summary.json` 的 `actual`，不能將各列相加。報告也包含 Gate 改善與退步次數、接受率、接受決定與直接解答是否滿分的一致率、候選分歧次數與比例及 Select 在分歧時的平均分。

## 實驗二　AFlow 搜尋

| 組別 | 可用的額外 operator |
|---|---|
| A | 無，AFlow 原有集合 |
| B | JevGate |
| C | JevSelect |
| D | JevGate、JevSelect |
| E | JevGate、JevSelect、JevRoute |

搜尋可自行省略 Jev。以報表中的 `jev_rate` 確認選中的工作流實際使用了多少 Jev。A 至 E 與舊 DMRL 實驗的組別定義不同。

- 每個種子的起始工作流只付費跑一次，供所有組共用。為了比較各組獨立執行成本，每組的累積數字都包含這筆相同的起始費。
- 每個候選預設在完整驗證集執行五遍。預設最多 20 次改寫，保留前三名和起點，以 AFlow 混合機率抽取父節點。前三名平均值連續五輪不變便停止。`--patience 0` 可關閉早停。
- 預設 `--kappa 0` 依分數選父節點。`--kappa 1` 會讓每增加一倍每題費用的候選少算一個百分點。各組共用相同規則。
- 最終保留逐題配對分數與最高分相差一個標準誤以內、每題成本最低的工作流。報表同時記錄最高分與入選者。test 只執行凍結的入選工作流，預設三遍。做過 test 的組別若要重搜，請另用新目錄。

| 資料集 | 驗證題數 | 測試題數 | 分數 |
|---|---:|---:|---|
| gsm8k | 264 | 1,055 | 正確率 |
| math | 119 | 486 | 正確率 |
| hotpotqa | 200 | 800 | F1 |
| drop | 200 | 800 | F1 |
| humaneval | 33 | 131 | 通過率 |
| mbpp | 86 | 341 | 通過率 |

## 結果與續跑

`runs/main/gsm8k/` 下有以下檔案。每次成功執行都會重建 CSV，單獨執行 report 不呼叫模型。

| 路徑 | 用途 |
|---|---|
| comparison.csv | 每個種子和方法的分數、每千題費用、每題 token、延遲、呼叫數、Jev 觸發率及各角色用量 |
| rounds.csv | 各輪父節點、分數、歷來最高分、累積費用、token、秒數和入選標記 |
| seed_0/fixed/validate/ | 每題候選、決策、各方法採用的路徑和彙總 |
| seed_0/search/template/ | 各組共用的第一輪 |
| seed_0/search/d/round_2/ | 工作流 graph.py、prompt.py、改寫、逐題輸出及驗證錯誤案例 |
| seed_0/search/d/summary.json | 驗證入選者和各輪用量 |
| seed_0/search/d/test/ | 獨立測試分數與逐題結果 |

相同指令會沿用已完成的題次及改寫。增加 `--rounds` 指定新的總次數。更換資料、模型、重複次數或排名策略需另用 `--run`。每個實驗目錄同時間只啟動一個寫入程序。

金額由回傳的 token 數與設定單價推算。輸入已包含快取，計費時單獨折算。缺失用量以 `missing_usage` 標示。遇到暫時性供應商錯誤會退避重試，失敗後中止以便續跑。未完成題次的費用、SDK 內部重試和中斷前未寫入的耗時可能無法復原。工作流本身的執行錯誤記為零分並另計，整輪錯誤會排除該候選。

## 實作

搜尋、提示和六種評分器沿用本機 dmrl 的 AFlow 實作（3b073c8），上游為 [FoundationAgents/AFlow](https://github.com/FoundationAgents/AFlow)。新 repo 可以獨立執行。生成的程式在隔離的 Linux 程序中執行，透過主程序呼叫獲准的 operator，上限為每題 32 次 operator 呼叫。公開測試會在主程序讀取後交給隔離程序執行。

- [operators.py](src/jev_aflow/operators.py) 和 [prompts.yaml](src/jev_aflow/prompts.yaml) 定義 operator 及搜尋時可見的介面。
- [fixed.py](src/jev_aflow/fixed.py) 定義固定實驗和逐題配對方法。
- [aflow.py](src/jev_aflow/aflow.py) 和 [evaluation.py](src/jev_aflow/evaluation.py) 負責生成、選擇和評分。
- [models.py](src/jev_aflow/models.py)、[records.py](src/jev_aflow/records.py) 和 [report.py](src/jev_aflow/report.py) 處理計量、續跑和報表。
