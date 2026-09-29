# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/main.py
import argparse
import os
import resource
import sys
import time
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

from graph_rag import GraphRAGPipeline
from semantic_cache import SemanticCache

load_dotenv(override=True)

# 初始化核心服務 (支援多主題)
cache = SemanticCache(db_path="./cache_db")
rag_pipeline = GraphRAGPipeline(db_path="./knowledge_db", graph_dir="./graph_data")

# 多輪對話記憶庫 (按主題隔離)
conversation_histories: Dict[str, List[Dict[str, str]]] = {}

app = FastAPI(title="語意快取與 GraphRAG 多主題知識庫系統")


def get_current_memory_mb() -> float:
    """取得當前行程實際佔用的實體記憶體 (RSS MB)"""
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return round(usage / (1024 * 1024), 2)
        else:
            return round(usage / 1024, 2)
    except Exception:
        return 0.0


class QueryRequest(BaseModel):
    question: str
    topic: str = "default"
    include_history: bool = True


class QueryResponse(BaseModel):
    answer: str
    topic: str
    is_cached: bool
    latency_ms: float
    similarity_score: Optional[float] = None
    graph_facts: List[str] = []
    retrieved_chunks_count: int = 0
    current_memory_mb: float = 0.0


class IngestRequest(BaseModel):
    title: str
    content: str
    topic: str = "default"


class CreateTopicRequest(BaseModel):
    topic: str


@app.get("/api/topics")
def handle_list_topics():
    return {"topics": rag_pipeline.list_topics()}


@app.post("/api/topics")
def handle_create_topic(req: CreateTopicRequest):
    topic_name = req.topic.strip()
    if not topic_name:
        raise HTTPException(status_code=400, detail="主題名稱不能為空")
    # 初始化主題資源
    rag_pipeline.get_kg(topic_name)
    rag_pipeline.get_collection(topic_name)
    return {"status": "success", "topic": topic_name, "topics": rag_pipeline.list_topics()}


@app.post("/api/query", response_model=QueryResponse)
def handle_query(req: QueryRequest):
    question = req.question.strip()
    topic = req.topic.strip() or "default"
    if not question:
        raise HTTPException(status_code=400, detail="問題不能為空")

    start_time = time.time()
    history = conversation_histories.setdefault(topic, [])

    # 1. 優先查詢指定主題的語意快取
    cached_result = cache.get(question, topic=topic)
    if cached_result:
        answer, similarity = cached_result
        total_time = (time.time() - start_time) * 1000

        # 寫入主題歷史
        history.append({"role": "user", "text": question})
        history.append({"role": "assistant", "text": answer})
        if len(history) > 10:
            conversation_histories[topic] = history[-10:]

        return QueryResponse(
            answer=answer,
            topic=topic,
            is_cached=True,
            latency_ms=round(total_time, 2),
            similarity_score=round(similarity, 4),
            graph_facts=[],
            retrieved_chunks_count=0,
            current_memory_mb=get_current_memory_mb(),
        )

    # 2. 快取未命中：執行主題 GraphRAG 混合檢索
    context_prefix = ""
    if req.include_history and history:
        recent_context = "\n".join(
            [f"{m['role']}: {m['text']}" for m in history[-4:]]
        )
        context_prefix = f"【近期對話歷史記憶】\n{recent_context}\n\n"

    augmented_question = context_prefix + question if context_prefix else question
    rag_result = rag_pipeline.query(augmented_question, topic=topic)
    answer = rag_result["answer"]

    # 3. 寫入快取與記憶
    cache.set(question, answer, topic=topic)
    history.append({"role": "user", "text": question})
    history.append({"role": "assistant", "text": answer})
    if len(history) > 10:
        conversation_histories[topic] = history[-10:]

    total_time = (time.time() - start_time) * 1000

    return QueryResponse(
        answer=answer,
        topic=topic,
        is_cached=False,
        latency_ms=round(total_time, 2),
        similarity_score=None,
        graph_facts=rag_result["graph_facts"],
        retrieved_chunks_count=len(rag_result["retrieved_chunks"]),
        current_memory_mb=get_current_memory_mb(),
    )


@app.post("/api/ingest")
def handle_ingest(req: IngestRequest):
    title = req.title.strip() or "Untitled_Doc"
    content = req.content.strip()
    topic = req.topic.strip() or "default"
    if not content:
        raise HTTPException(status_code=400, detail="文檔內容不能為空")

    stats = rag_pipeline.ingest_document(content, doc_name=title, topic=topic)
    kg = rag_pipeline.get_kg(topic)
    return {
        "status": "success",
        "topic": topic,
        "doc_title": title,
        "chunks_indexed": stats["chunks"],
        "triplets_extracted": stats["triplets"],
        "total_graph_nodes": kg.graph.number_of_nodes(),
        "total_graph_edges": kg.graph.number_of_edges(),
        "current_memory_mb": get_current_memory_mb(),
    }


@app.get("/api/status")
def handle_status(topic: str = Query("default")):
    kg = rag_pipeline.get_kg(topic)
    coll = rag_pipeline.get_collection(topic)
    history = conversation_histories.get(topic, [])
    return {
        "topic": topic,
        "cache_count": cache.count(topic=topic),
        "graph_nodes": kg.graph.number_of_nodes(),
        "graph_edges": kg.graph.number_of_edges(),
        "vector_chunks": coll.count(),
        "conversation_turns": len(history) // 2,
        "current_memory_mb": get_current_memory_mb(),
        "all_topics": rag_pipeline.list_topics(),
    }


@app.post("/api/clear_history")
def handle_clear_history(topic: str = Query("default")):
    if topic in conversation_histories:
        conversation_histories[topic].clear()
    return {"status": "success", "message": f"主題 【{topic}】 的對話記憶已清除"}


@app.get("/", response_class=HTMLResponse)
def index_page():
    return """
<!DOCTYPE html>
<html lang="zh-TW">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>語意快取 + GraphRAG 多主題知識庫</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg-main: #0c0f17;
      --card-bg: rgba(22, 28, 45, 0.85);
      --card-border: rgba(255, 255, 255, 0.08);
      --accent-blue: #3b82f6;
      --accent-cyan: #06b6d4;
      --accent-green: #10b981;
      --accent-purple: #8b5cf6;
      --accent-orange: #f59e0b;
      --text-main: #f3f4f6;
      --text-muted: #9ca3af;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at 10% 20%, #151c33 0%, var(--bg-main) 90%);
      color: var(--text-main);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      padding: 1rem 2rem;
      border-bottom: 1px solid var(--card-border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: rgba(12, 15, 23, 0.7);
      backdrop-filter: blur(12px);
    }
    .brand { font-size: 1.25rem; font-weight: 700; background: linear-gradient(90deg, #60a5fa, #a78bfa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    
    .topic-bar {
      display: flex;
      align-items: center;
      gap: 8px;
      background: rgba(30, 41, 59, 0.6);
      padding: 6px 12px;
      border-radius: 12px;
      border: 1px solid var(--card-border);
    }
    .topic-select {
      background: transparent;
      border: none;
      color: #fff;
      font-weight: 600;
      font-size: 0.95rem;
      outline: none;
      cursor: pointer;
    }
    .topic-select option { background: #1e293b; color: #fff; }

    .header-badges { display: flex; gap: 10px; align-items: center; }
    .mem-badge { font-size: 0.85rem; color: #a78bfa; background: rgba(139, 92, 246, 0.1); border: 1px solid rgba(139, 92, 246, 0.25); padding: 4px 12px; border-radius: 999px; font-weight: 600; }
    .status-badge { font-size: 0.85rem; color: var(--accent-cyan); background: rgba(6, 182, 212, 0.1); border: 1px solid rgba(6, 182, 212, 0.25); padding: 4px 12px; border-radius: 999px; }
    
    .container {
      max-width: 1240px;
      margin: 1.5rem auto;
      padding: 0 1.5rem;
      display: grid;
      grid-template-columns: 380px 1fr;
      gap: 1.5rem;
      flex: 1;
      width: 100%;
    }
    .panel {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 1.5rem;
      display: flex;
      flex-direction: column;
      box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    h2 { font-size: 1.05rem; margin-bottom: 1rem; color: #e5e7eb; display: flex; align-items: center; justify-content: space-between; }
    
    input, textarea {
      width: 100%;
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 8px;
      color: #fff;
      padding: 10px 12px;
      font-size: 0.9rem;
      margin-bottom: 0.75rem;
      transition: border-color 0.2s;
    }
    input:focus, textarea:focus { border-color: var(--accent-blue); outline: none; }
    textarea { resize: vertical; min-height: 120px; }
    
    button {
      background: linear-gradient(135deg, #2563eb, #3b82f6);
      color: #fff;
      border: none;
      padding: 10px 16px;
      border-radius: 8px;
      font-weight: 600;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      transition: opacity 0.2s, transform 0.1s;
    }
    button:hover { opacity: 0.9; }
    button:active { transform: scale(0.98); }
    .btn-secondary { background: rgba(255, 255, 255, 0.08); border: 1px solid var(--card-border); font-size: 0.8rem; padding: 4px 10px; }
    
    .chat-box {
      flex: 1;
      overflow-y: auto;
      max-height: 520px;
      display: flex;
      flex-direction: column;
      gap: 1rem;
      margin-bottom: 1rem;
      padding-right: 6px;
    }
    .message {
      padding: 1rem;
      border-radius: 12px;
      line-height: 1.6;
      font-size: 0.95rem;
    }
    .msg-user {
      background: rgba(59, 130, 246, 0.15);
      border: 1px solid rgba(59, 130, 246, 0.3);
      align-self: flex-end;
      max-width: 85%;
    }
    .msg-assistant {
      background: rgba(30, 41, 59, 0.7);
      border: 1px solid var(--card-border);
      align-self: flex-start;
      max-width: 95%;
      width: 100%;
    }
    
    .badge {
      display: inline-block;
      font-size: 0.75rem;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 6px;
      margin-right: 6px;
    }
    .badge-hit { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-miss { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-topic { background: rgba(96, 165, 250, 0.15); color: #93c5fd; border: 1px solid rgba(96, 165, 250, 0.3); }
    
    .facts-list {
      background: rgba(15, 23, 42, 0.4);
      border-left: 3px solid var(--accent-cyan);
      padding: 8px 12px;
      margin: 8px 0;
      font-size: 0.85rem;
      color: #94a3b8;
    }
    .stats-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 1rem;
    }
    .stat-box {
      background: rgba(15, 23, 42, 0.4);
      border: 1px solid var(--card-border);
      border-radius: 10px;
      padding: 10px;
      text-align: center;
      font-size: 0.8rem;
      color: var(--text-muted);
    }
    .stat-val { font-size: 1.15rem; font-weight: 700; color: #fff; margin-top: 4px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">⚡ SemanticCache + GraphRAG 多主題知識庫</div>
    
    <!-- 頂部主題切換器 -->
    <div class="topic-bar">
      <span style="font-size: 0.85rem; color: var(--text-muted);">📚 主題工作區:</span>
      <select id="topic-selector" class="topic-select" onchange="onTopicChange()">
        <option value="default">default (預設)</option>
      </select>
      <button class="btn-secondary" onclick="promptCreateTopic()" style="padding: 2px 8px; font-size: 0.8rem;">➕ 新增主題</button>
    </div>

    <div class="header-badges">
      <div class="mem-badge" id="top-mem">🧠 實體記憶體: -- MB</div>
      <div class="status-badge" id="backend-status">● 守護行程 (M2 16GB)</div>
    </div>
  </header>

  <div class="container">
    <!-- 左側：知識匯入與狀態 -->
    <div class="panel">
      <h2>
        <span>📥 匯入知識文檔</span>
        <span id="current-topic-tag" style="font-size: 0.8rem; color: var(--accent-cyan);">[主題: default]</span>
      </h2>
      <input type="text" id="doc-title" placeholder="文檔標題 (例：AI_晶片代工關係)">
      <textarea id="doc-content" placeholder="請在此貼上文章內容或 Markdown 筆記... (系統將自動完成段落切塊並抽取該主題專屬的實體圖譜)"></textarea>
      <button onclick="ingestDoc()" id="btn-ingest">🚀 匯入至當前主題</button>

      <div class="stats-grid">
        <div class="stat-box">當前主題快取筆數<div class="stat-val" id="stat-cache">-</div></div>
        <div class="stat-box">本機記憶體佔用<div class="stat-val" id="stat-mem" style="color:#a78bfa;">- MB</div></div>
        <div class="stat-box">主題圖譜節點 (Nodes)<div class="stat-val" id="stat-nodes">-</div></div>
        <div class="stat-box">主題圖譜關係 (Edges)<div class="stat-val" id="stat-edges">-</div></div>
      </div>
    </div>

    <!-- 右側：智慧問答聊天區 -->
    <div class="panel">
      <h2>
        <span id="chat-title">💬 知識庫即時問答</span>
        <button class="btn-secondary" onclick="clearChat()">🧹 清除當前主題記憶</button>
      </h2>
      <div class="chat-box" id="chat-box">
        <div class="message msg-assistant">
          👋 你好！我是你的本機多主題私有知識庫助手。<br>
          已啟用 <strong>語意快取 (Semantic Cache)</strong>、<strong>GraphRAG 知識圖譜</strong> 與 <strong>主題記憶庫</strong>。請選擇主題並在下方提問！
        </div>
      </div>

      <div style="display: flex; gap: 8px;">
        <input type="text" id="user-input" placeholder="在當前主題下提問... (支援跨實體圖譜關聯推理)" onkeydown="if(event.key==='Enter') sendQuery()">
        <button onclick="sendQuery()" style="width: 120px;" id="btn-send">發送提問</button>
      </div>
    </div>
  </div>

  <script>
    let currentTopic = 'default';

    async function fetchTopics() {
      try {
        const res = await fetch('/api/topics');
        const data = await res.json();
        const sel = document.getElementById('topic-selector');
        sel.innerHTML = '';
        data.topics.forEach(t => {
          const opt = document.createElement('option');
          opt.value = t;
          opt.innerText = t + (t === 'default' ? ' (預設)' : '');
          if (t === currentTopic) opt.selected = true;
          sel.appendChild(opt);
        });
      } catch (e) {
        console.error(e);
      }
    }

    async function promptCreateTopic() {
      const name = prompt('請輸入新主題工作區名稱 (例: medical, legal, nvidia_project):');
      if (!name || !name.trim()) return;
      const safeName = name.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '_');
      
      try {
        const res = await fetch('/api/topics', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({topic: safeName})
        });
        const data = await res.json();
        currentTopic = safeName;
        await fetchTopics();
        onTopicChange();
      } catch (e) {
        alert('建立主題失敗: ' + e);
      }
    }

    function onTopicChange() {
      currentTopic = document.getElementById('topic-selector').value;
      document.getElementById('current-topic-tag').innerText = `[主題: ${currentTopic}]`;
      document.getElementById('chat-title').innerText = `💬 知識庫即時問答 (${currentTopic})`;
      
      const chatBox = document.getElementById('chat-box');
      chatBox.innerHTML = `
        <div class="message msg-assistant">
          🔄 已切換至主題工作區：<strong>【${currentTopic}】</strong>。<br>
          後續的所有知識檢索、向量搜尋與語意快取將在此主題獨立運行！
        </div>
      `;
      updateStats();
    }

    async function updateStats() {
      try {
        const res = await fetch(`/api/status?topic=${encodeURIComponent(currentTopic)}`);
        const data = await res.json();
        document.getElementById('stat-cache').innerText = data.cache_count;
        document.getElementById('stat-nodes').innerText = data.graph_nodes;
        document.getElementById('stat-edges').innerText = data.graph_edges;
        document.getElementById('stat-mem').innerText = data.current_memory_mb + ' MB';
        document.getElementById('top-mem').innerText = '🧠 實體記憶體: ' + data.current_memory_mb + ' MB';
      } catch (e) {
        console.error(e);
      }
    }

    async function clearChat() {
      if (!confirm(`確定要清除主題【${currentTopic}】的對話歷史記憶嗎？`)) return;
      try {
        await fetch(`/api/clear_history?topic=${encodeURIComponent(currentTopic)}`, {method: 'POST'});
        const chatBox = document.getElementById('chat-box');
        chatBox.innerHTML = `
          <div class="message msg-assistant">
            🧹 主題【${currentTopic}】的歷史記憶已清除完成。
          </div>
        `;
        updateStats();
      } catch (e) {
        alert('清除失敗: ' + e);
      }
    }

    async function ingestDoc() {
      const title = document.getElementById('doc-title').value.trim();
      const content = document.getElementById('doc-content').value.trim();
      if (!content) return alert('請輸入內容');

      const btn = document.getElementById('btn-ingest');
      btn.disabled = true;
      btn.innerText = `⏳ 匯入至 ${currentTopic} 中...`;

      try {
        const res = await fetch('/api/ingest', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({title, content, topic: currentTopic})
        });
        const data = await res.json();
        alert(`✅ 成功匯入至主題【${currentTopic}】！\\n- 索引向量塊：${data.chunks_indexed} 個\\n- 萃取實體關係：${data.triplets_extracted} 個`);
        document.getElementById('doc-title').value = '';
        document.getElementById('doc-content').value = '';
        updateStats();
      } catch (e) {
        alert('匯入失敗：' + e);
      } finally {
        btn.disabled = false;
        btn.innerText = '🚀 匯入至當前主題';
      }
    }

    async function sendQuery() {
      const input = document.getElementById('user-input');
      const question = input.value.trim();
      if (!question) return;

      const chatBox = document.getElementById('chat-box');
      
      const userMsg = document.createElement('div');
      userMsg.className = 'message msg-user';
      userMsg.innerText = question;
      chatBox.appendChild(userMsg);
      input.value = '';

      const loadingMsg = document.createElement('div');
      loadingMsg.className = 'message msg-assistant';
      loadingMsg.innerText = `🔍 正在【${currentTopic}】主題中檢索 (快取 / 知識圖譜)...`;
      chatBox.appendChild(loadingMsg);
      chatBox.scrollTop = chatBox.scrollHeight;

      try {
        const res = await fetch('/api/query', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({question, topic: currentTopic})
        });
        const data = await res.json();
        
        loadingMsg.remove();

        const botMsg = document.createElement('div');
        botMsg.className = 'message msg-assistant';

        let badgeHtml = `<span class="badge badge-topic">📂 ${data.topic}</span>`;
        badgeHtml += data.is_cached
          ? `<span class="badge badge-hit">🎯 語意快取命中 (相似度 ${data.similarity_score})</span>`
          : `<span class="badge badge-miss">🤖 GraphRAG 混合生成</span>`;
        badgeHtml += `<span style="font-size:0.75rem; color:#9ca3af;">⏱️ 耗時 ${data.latency_ms} ms</span>`;

        let factsHtml = '';
        if (data.graph_facts && data.graph_facts.length > 0) {
          factsHtml = '<div class="facts-list"><strong>🕸️ 知識圖譜關聯路徑：</strong><br>' + 
            data.graph_facts.map(f => `• ${f}`).join('<br>') + '</div>';
        }

        botMsg.innerHTML = `
          <div style="margin-bottom: 8px;">${badgeHtml}</div>
          ${factsHtml}
          <div style="white-space: pre-wrap; margin-top: 6px;">${data.answer}</div>
        `;
        chatBox.appendChild(botMsg);
        chatBox.scrollTop = chatBox.scrollHeight;
        updateStats();
      } catch (e) {
        loadingMsg.innerText = '❌ 查詢發生錯誤：' + e;
      }
    }

    fetchTopics().then(updateStats);
    setInterval(updateStats, 5000);
  </script>
</body>
</html>
    """


def run_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", type=str, default="default", help="指定主題工作區")
    cli_args, _ = parser.parse_known_args()
    active_topic = cli_args.topic

    print("=" * 65)
    print(f"🚀 啟動互動式命令列 (CLI 模式) - 主題工作區: 【{active_topic}】")
    print("   (輸入 'topic <名稱>' 切換主題，'clear' 清除記憶，'exit' 退出)")
    print("=" * 65)

    while True:
        try:
            q = input(f"\n👉 [{active_topic}] 請輸入問題: ").strip()
            if not q:
                continue
            if q.lower() in ["exit", "quit"]:
                print("👋 再見！")
                break
            if q.lower().startswith("topic "):
                new_topic = q.split(" ", 1)[1].strip()
                if new_topic:
                    active_topic = new_topic
                    print(f"🔄 已切換至主題：【{active_topic}】")
                continue
            if q.lower() == "clear":
                if active_topic in conversation_histories:
                    conversation_histories[active_topic].clear()
                print(f"🧹 主題【{active_topic}】對話記憶已清空。")
                continue

            start = time.time()
            cached_res = cache.get(q, topic=active_topic)
            history = conversation_histories.setdefault(active_topic, [])

            if cached_res:
                ans, score = cached_res
                history.append({"role": "user", "text": q})
                history.append({"role": "assistant", "text": ans})
                ms = (time.time() - start) * 1000
                print(f"🎯 【快取命中 (Cache Hit)】! 相似度: {score:.4f} (耗時 {ms:.2f} ms)")
                print(f"📝 回答: {ans.strip()}")
            else:
                print(f"💨 【快取未命中】正在【{active_topic}】主題執行 GraphRAG 混合檢索...")
                context_prefix = ""
                if history:
                    recent = "\n".join(
                        [f"{m['role']}: {m['text']}" for m in history[-4:]]
                    )
                    context_prefix = f"【近期對話歷史記憶】\n{recent}\n\n"

                res = rag_pipeline.query(context_prefix + q, topic=active_topic)
                ans = res["answer"]
                cache.set(q, ans, topic=active_topic)
                history.append({"role": "user", "text": q})
                history.append({"role": "assistant", "text": ans})
                ms = (time.time() - start) * 1000
                print(f"🤖 【GraphRAG 生成】(總耗時 {ms:.2f} ms)")
                if res["graph_facts"]:
                    print("🕸️ 【關聯圖譜事實】:")
                    for f in res["graph_facts"]:
                        print(f"   {f}")
                print(f"📝 回答:\n{ans.strip()}")
            print(f"🧠 目前實體記憶體佔用: {get_current_memory_mb()} MB")
        except KeyboardInterrupt:
            print("\n👋 程式結束。")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", action="store_true", help="以純命令列互動模式執行")
    parser.add_argument("--topic", type=str, default="default", help="指定初始主題 (CLI 模式有效)")
    parser.add_argument("--port", type=int, default=8000, help="Web 服務連接埠")
    args = parser.parse_args()

    if args.cli:
        run_cli()
    else:
        print("=" * 65)
        print("🌐 啟動 FastAPI Web 多主題知識庫服務...")
        print(f"👉 請在瀏覽器開啟: http://127.0.0.1:{args.port}")
        print("=" * 65)
        uvicorn.run(app, host="127.0.0.1", port=args.port)
