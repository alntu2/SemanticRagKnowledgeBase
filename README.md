# SemanticRagKnowledgeBase ⚡

> **輕量、完全免費 (100% Free)、具備語意快取 (Semantic Cache) 與知識圖譜 (GraphRAG) 的自託管私有個人知識庫**
> 針對 Apple Silicon (MacBook Air M2 16GB) 深度優化，記憶體佔用僅 ~150MB，推論極速且無散熱負擔。

---

## 🌟 核心特色 (Key Features)

1. **雙層加速架構 (Dual-Tier Acceleration)**
   * **本地語意快取 (Semantic Cache Layer)：** 以向量相似度（預設 `>= 0.88`）攔截重複/相似查詢，秒級命中歷史問答，延遲 `< 50ms`，節省 API 配額與網路開銷。
   * **知識圖譜增強檢索 (GraphRAG)：** 自動抽取實體三元組 (Entity Triplets)，構建關係圖譜，支援跨段落多跳躍 (Multi-hop) 關聯推理。
2. **多主題工作區隔離 (Multi-Topic / Workspace Isolation)**
   * 支援自由建立多個不同專業主題（如：`技術筆記`、`法律合約`、`醫療研究`、`投資理財`）。
   * 每個主題享有獨立的**向量集合 (Vector Collections)**、**實體關係圖譜 (Graph Namespaces)** 與 **語意快取 (Scoped Cache)**，徹底杜絕跨領域語意污染。
3. **完全免費運作 (100% Free Tier)**
   * 主力推論：Google Gemini 3.6 Flash
   * 向量嵌入：Google `gemini-embedding-2`
   * 本地儲存：ChromaDB + NetworkX，零外部資料庫依賴。
4. **MacBook Air M2 友善**
   * 無需本地載入龐大 LLM 權重，整體系統實體記憶體佔用 **< 200 MB**，零發熱、不降頻。
5. **守護行程 (Daemon) 與即時記憶體監控**
   * 一鍵背景啟動/停止腳本 (`server.sh`)。
   * Web 介面即時動態展示系統記憶體用量與知識圖譜拓撲統計。
   * 支援多輪上下文對話記憶 (Conversation Memory)。

---

## 🚀 快速開始 (Quick Start)

### 1. 複製專案與建立環境
```bash
git clone https://github.com/alntu2/SemanticRagKnowledgeBase.git
cd SemanticRagKnowledgeBase

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. 設定 API 金鑰
複製範本檔案並填入你的免費 Google AI Studio API Key：
```bash
cp .env.example .env
```
編輯 `.env`：
```ini
GEMINI_API_KEY="你的_GEMINI_API_KEY"
GEMINI_MODEL="gemini-3.6-flash"
EMBEDDING_MODEL="gemini-embedding-2"
SIMILARITY_THRESHOLD=0.88
```

### 3. 啟動服務

#### 方式 A：以背景守護行程 (Daemon) 執行 (推薦)
```bash
# 啟動背景服務
./server.sh start

# 查看運行狀態與即時記憶體佔用
./server.sh status

# 停止服務
./server.sh stop
```

#### 方式 B：前台啟動 Web 服務
```bash
python main.py
```
啟動後在瀏覽器開啟：`http://127.0.0.1:8000`

#### 方式 C：純命令列互動 (CLI 模式)
```bash
python main.py --cli
```

---

## 📂 專案架構 (Project Structure)

```
.
├── main.py              # FastAPI 後端服務與現代化 Web 視覺介面
├── semantic_cache.py    # 本地向量語意快取核心模組 (ChromaDB)
├── graph_rag.py         # GraphRAG 實體關係圖譜與混合檢索管線 (NetworkX)
├── server.sh            # 背景守護行程 (Daemon) 管理腳本
├── SOP.md               # 系統建置標準作業程序與 Checkpoint 驗收紀錄
├── test_api.py          # Gemini API 連線與權限驗證腳本
├── test_cache.py        # 語意快取命中率與延遲驗證腳本
├── test_graph_rag.py    # GraphRAG 實體萃取與跨段落推理測試腳本
├── requirements.txt     # 專案 Python 依賴套件清單
└── .env.example         # 環境變數設定範本檔
```

---

## 📄 License
MIT License
