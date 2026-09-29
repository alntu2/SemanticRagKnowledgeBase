# SOP.md - 語意快取與 GraphRAG 知識庫建置標準作業程序

> **目標：** 在 MacBook Air M2 (16GB RAM) 上建置輕量、完全免費 (100% Free)、具備「語意快取 (Semantic Cache)」與「圖譜增強檢索 (GraphRAG)」的本機個人知識庫。
> **推論核心：** Google Gemini 3.6 Flash (Free Tier API) + `gemini-embedding-2`
> **執行原則：** 採用人工確認與漸進式指令執行，每階段均設有驗證檢查點 (Checkpoint)。

---

## 階段總覽與檢查點清單 (Phases & Checkpoints)

- [x] **Step 1:** Python 虛擬環境 (Virtual Environment) 建立與依賴安裝
  - **Checkpoint 1:** 虛擬環境啟動正常，套件版本無衝突。(已通過)
- [x] **Step 2:** 環境變數配置與 Gemini API 免費金鑰連線驗證
  - **Checkpoint 2:** 成功以 Gemini 3.6 Flash API 取得推論回應。(已通過)
- [x] **Step 3:** 本地語意快取層 (Semantic Cache Layer) 實作與驗證
  - **Checkpoint 3:** 相似度問答命中快取，未消耗 API 額度。(已通過)
- [x] **Step 4:** 輕量 GraphRAG 核心管線 (Chunking + Entity Graph + Vector Store)
  - **Checkpoint 4:** 知識庫文件成功建構向量索引與實體關係圖 (Entity Graph)。(已通過)
- [x] **Step 5:** 互動式 CLI / 現代化 Web 介面整合與端到端測試
  - **Checkpoint 5:** 完整問答檢索流暢，圖譜關聯正確反饋，Daemon 背景守護與記憶體監控就緒。(已通過)

---

## Step 1: 建立虛擬環境與安裝依賴 (Environment Setup)

### 1.1 執行指令
在專案根目錄執行以下指令：

```bash
# 1. 建立 Python 虛擬環境
python3 -m venv venv

# 2. 啟動虛擬環境
source venv/bin/activate

# 3. 升級 pip
pip install --upgrade pip

# 4. 安裝核心套件 (Google GenAI SDK, ChromaDB, NetworkX, FastAPI, Uvicorn)
pip install google-genai chromadb networkx pydantic python-dotenv fastapi uvicorn tabulate
```

### 1.2 驗證檢查點 (Checkpoint 1)
執行以下指令確認核心套件可正常匯入：
```bash
python -c "import google.genai, chromadb, networkx, fastapi; print('✅ Checkpoint 1 Passed: 所有核心依賴安裝成功！')"
```
* **預期結果：** 終端機輸出 `✅ Checkpoint 1 Passed: 所有核心依賴安裝成功！`，無任何報錯。

---

## Step 2: 設定環境變數與驗證 Gemini API (API Configuration)

### 2.1 取得 API 金鑰
至 [Google AI Studio](https://aistudio.google.com/) 點擊 **Get API key** 建立免費 API Key。

### 2.2 建立 `.env` 設定檔
```bash
cat << 'EOF' > .env
GEMINI_API_KEY="你的_GEMINI_API_KEY_貼在這邊"
GEMINI_MODEL="gemini-1.5-flash"
EMBEDDING_MODEL="text-embedding-004"
SIMILARITY_THRESHOLD=0.88
EOF
```

### 2.3 執行 API 連線測試指令
建立並執行連線測試腳本 `test_api.py`：
```bash
python - << 'EOF'
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key or "你的" in api_key:
    print("❌ 請先在 .env 中填入正確的 GEMINI_API_KEY")
    exit(1)

client = genai.Client(api_key=api_key)
response = client.models.generate_content(
    model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
    contents="請用一句話介紹什麼是語意快取 (Semantic Cache)。"
)
print("✅ Checkpoint 2 Passed! API 回應如下：\n", response.text)
EOF
```

### 2.4 驗證檢查點 (Checkpoint 2)
* **預期結果：** 終端機印出 Gemini 繁體中文回應，確認 Gemini 1.5 Flash 免費額度存取正常。

---

## Step 3: 建立本機語意快取模組 (Semantic Cache Layer)

### 3.1 實作原理
使用 ChromaDB 或本地向量儲存查詢 (Query) 及其嵌入向量 (Embedding)。當新查詢進入時：
1. 轉換查詢為嵌入向量。
2. 計算與快取記錄的最高相似度 (Cosine Similarity)。
3. 若高於閥值 (`>= 0.88`)，直接返回本地快取的回答，**延遲 < 50ms 且不花費任何 API 呼叫**。
4. 若低於閥值，才呼叫 Gemini 生成回應，並將結果存入快取。

### 3.2 驗證檢查點 (Checkpoint 3)
* 第一次輸入：「蘋果是一間什麼公司？」→ 觸發 API 呼叫，耗時約 500-1000ms。
* 第二次輸入：「請介紹一下蘋果這家公司」→ 觸發語意快取 (Semantic Cache Hit)，耗時 `< 50ms`，顯示命中快取。

---

## Step 4: 輕量 GraphRAG 實作 (Knowledge Graph + Vector Retrieval)

### 4.1 實作架構
1. **文本分塊 (Chunking)：** 將輸入文檔切分為 300-500 字元的區塊。
2. **實體關係抽取 (Entity Extraction)：** 利用 Gemini 1.5 Flash 結構化輸出 (JSON Mode) 提取文本中的 `(實體A, 關係, 實體B)` 三元組 (Triplets)。
3. **記憶體圖譜 (In-Memory Graph)：** 使用 `NetworkX` 儲存實體關係圖。
4. **混合檢索 (Hybrid Retrieval)：**
   - 語意相似段落 (Dense Retrieval)
   - 圖關聯路徑 (Multi-hop Traversal)：由查詢實體出發，擴展出相關實體脈絡。

### 4.2 驗證檢查點 (Checkpoint 4)
* 餵入測試文檔後，可檢視實體節點 (Nodes) 與關聯邊 (Edges)。
* 查詢複雜關聯（如「A 與 C 的間接合作關係」）時，檢索脈絡能準確包含圖譜路徑。

---

## Step 5: 整合服務與端到端驗證 (Integration & Verification)

### 5.1 啟動指令
提供簡易 CLI 問答介面或啟動 FastAPI 服務：
```bash
python main.py
```

### 5.2 驗證檢查點 (Checkpoint 5)
* 可以在命令列或瀏覽器中進行流暢問答。
* 輸出資訊包含：
  - 是否命中快取 (Cache Hit: Yes/No)
  - 檢索到的向量文本區塊 (Retrieved Chunks)
  - 關聯知識圖譜實體 (Graph Entities)
  - 最終精準答案 (Final Answer)
