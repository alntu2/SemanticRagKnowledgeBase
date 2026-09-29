# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/graph_rag.py
import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Set, Tuple
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
import networkx as nx

load_dotenv(override=True)


class KnowledgeGraph:
    """輕量本機知識圖譜 (使用 NetworkX，支援多主題命名空間)"""

    def __init__(self, topic: str = "default", base_dir: str = "./graph_data"):
        self.topic = "".join([c if c.isalnum() else "_" for c in topic.strip()]) or "default"
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)
        self.storage_path = os.path.join(base_dir, f"graph_{self.topic}.json")
        self.graph = nx.DiGraph()
        self.load()

    def add_triplet(self, source: str, relation: str, target: str) -> None:
        src = source.strip()
        rel = relation.strip()
        tgt = target.strip()
        if not src or not tgt or not rel:
            return
        self.graph.add_node(src)
        self.graph.add_node(tgt)
        self.graph.add_edge(src, tgt, relation=rel)

    def get_related_facts(self, entities: List[str], max_hops: int = 1) -> List[str]:
        """從指定實體出發，遍歷鄰居節點取得關聯事實"""
        facts = []
        visited_edges: Set[Tuple[str, str]] = set()

        for entity in entities:
            matched_nodes = [
                n for n in self.graph.nodes() if entity in n or n in entity
            ]
            for start_node in matched_nodes:
                for neighbor in self.graph.successors(start_node):
                    edge = (start_node, neighbor)
                    if edge not in visited_edges:
                        rel = self.graph.edges[start_node, neighbor].get(
                            "relation", "關聯"
                        )
                        facts.append(f"【實體關聯】[{start_node}] --({rel})--> [{neighbor}]")
                        visited_edges.add(edge)

                for predecessor in self.graph.predecessors(start_node):
                    edge = (predecessor, start_node)
                    if edge not in visited_edges:
                        rel = self.graph.edges[predecessor, start_node].get(
                            "relation", "關聯"
                        )
                        facts.append(
                            f"【實體關聯】[{predecessor}] --({rel})--> [{start_node}]"
                        )
                        visited_edges.add(edge)

        return facts

    def save(self) -> None:
        """持久化儲存圖譜為 JSON"""
        data = {
            "topic": self.topic,
            "nodes": list(self.graph.nodes()),
            "edges": [
                {"source": u, "target": v, "relation": d.get("relation", "")}
                for u, v, d in self.graph.edges(data=True)
            ],
        }
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self) -> None:
        """載入既有主題圖譜資料"""
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for node in data.get("nodes", []):
                    self.graph.add_node(node)
                for edge in data.get("edges", []):
                    self.graph.add_edge(
                        edge["source"], edge["target"], relation=edge["relation"]
                    )
            except Exception:
                pass


class GraphRAGPipeline:
    """整合向量檢索與多主題知識圖譜的 GraphRAG 檢索管線"""

    def __init__(self, db_path: str = "./knowledge_db", graph_dir: str = "./graph_data"):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.chat_model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        self.embed_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")
        self.graph_dir = graph_dir
        self.db_path = db_path

        self.client = genai.Client(api_key=self.api_key)
        os.makedirs(db_path, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=db_path)

        self._graphs: Dict[str, KnowledgeGraph] = {}
        self._collections: Dict[str, chromadb.Collection] = {}

    def get_kg(self, topic: str = "default") -> KnowledgeGraph:
        """取得指定主題的知識圖譜實體"""
        safe_topic = "".join([c if c.isalnum() else "_" for c in topic.strip()]) or "default"
        if safe_topic not in self._graphs:
            self._graphs[safe_topic] = KnowledgeGraph(topic=safe_topic, base_dir=self.graph_dir)
        return self._graphs[safe_topic]

    def get_collection(self, topic: str = "default") -> chromadb.Collection:
        """取得指定主題的向量資料庫集合"""
        safe_topic = "".join([c if c.isalnum() else "_" for c in topic.strip()]) or "default"
        coll_name = f"chunks_{safe_topic}"
        if coll_name not in self._collections:
            self._collections[coll_name] = self.chroma_client.get_or_create_collection(
                name=coll_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[coll_name]

    def list_topics(self) -> List[str]:
        """列出系統中所有已存在的主題工作區"""
        topics = set(["default"])
        # 從圖譜檔案掃描
        if os.path.exists(self.graph_dir):
            for fname in os.listdir(self.graph_dir):
                if fname.startswith("graph_") and fname.endswith(".json"):
                    topic_name = fname[6:-5]
                    topics.add(topic_name)
        # 從 Chroma 集合掃描
        try:
            for coll in self.chroma_client.list_collections():
                if coll.name.startswith("chunks_"):
                    topics.add(coll.name[7:])
        except Exception:
            pass
        return sorted(list(topics))

    def _generate_with_retry(self, contents: Any, config: Any = None, max_retries: int = 3):
        """處理 Google API 503 暫態過載之指數退避重試"""
        last_error = None
        for attempt in range(max_retries):
            try:
                return self.client.models.generate_content(
                    model=self.chat_model,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_error = e
                wait_time = 2 * (attempt + 1)
                print(f"⚠️ API 暫時繁忙 (503)，等待 {wait_time} 秒後重試 (第 {attempt+1}/{max_retries} 次)...")
                time.sleep(wait_time)
        raise last_error

    def _get_embedding(self, text: str) -> list[float]:
        result = self.client.models.embed_content(
            model=self.embed_model,
            contents=text,
        )
        if hasattr(result, "embedding") and hasattr(result.embedding, "values"):
            return result.embedding.values
        elif hasattr(result, "embeddings") and len(result.embeddings) > 0:
            return result.embeddings[0].values
        raise ValueError("無法解析嵌入向量")

    def _split_text(self, text: str, chunk_size: int = 350) -> List[str]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        for p in paragraphs:
            if len(p) <= chunk_size:
                chunks.append(p)
            else:
                for i in range(0, len(p), chunk_size):
                    chunks.append(p[i : i + chunk_size])
        return chunks

    def extract_triplets(self, text: str) -> List[Dict[str, str]]:
        prompt = f"""請從以下文本中提取關鍵實體之間的關係三元組 (主體, 關係, 客體)。
請嚴格使用繁體中文，並以純 JSON 格式輸出：
{{"triplets": [{{"source": "實體A", "relation": "關係動作", "target": "實體B"}}]}}

待分析文本：
\"\"\"{text}\"\"\"
"""
        try:
            response = self._generate_with_retry(
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            parsed = json.loads(response.text)
            return parsed.get("triplets", [])
        except Exception:
            return []

    def ingest_document(self, text: str, doc_name: str = "doc", topic: str = "default") -> Dict[str, int]:
        """匯入知識文檔至指定主題"""
        collection = self.get_collection(topic)
        kg = self.get_kg(topic)
        chunks = self._split_text(text)
        new_triplets_count = 0

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{topic}_{doc_name}_chunk_{idx}_{uuid.uuid4().hex[:6]}"
            emb = self._get_embedding(chunk)
            collection.add(
                ids=[chunk_id],
                embeddings=[emb],
                documents=[chunk],
                metadatas=[{"doc_name": doc_name, "chunk_index": idx, "topic": topic}],
            )

            triplets = self.extract_triplets(chunk)
            for t in triplets:
                if t.get("source") and t.get("relation") and t.get("target"):
                    kg.add_triplet(t["source"], t["relation"], t["target"])
                    new_triplets_count += 1

        kg.save()
        return {"chunks": len(chunks), "triplets": new_triplets_count}

    def query(self, question: str, topic: str = "default", top_k: int = 3) -> Dict[str, Any]:
        """GraphRAG 指定主題混合檢索"""
        collection = self.get_collection(topic)
        kg = self.get_kg(topic)

        # 1. 向量相似度檢索
        retrieved_chunks = []
        if collection.count() > 0:
            q_emb = self._get_embedding(question)
            search_res = collection.query(
                query_embeddings=[q_emb],
                n_results=min(top_k, collection.count()),
                include=["documents"],
            )
            if search_res["documents"]:
                retrieved_chunks = search_res["documents"][0]

        # 2. 實體圖譜遍歷
        candidate_entities = [w for w in re.split(r"[\s,，、？?與和的]", question) if len(w) >= 2]
        graph_facts = kg.get_related_facts(candidate_entities)

        # 3. 提示詞組裝
        context_parts = []
        if retrieved_chunks:
            context_parts.append("### 【相關文檔段落 (Vector Chunks)】")
            for i, chunk in enumerate(retrieved_chunks, 1):
                context_parts.append(f"{i}. {chunk}")

        if graph_facts:
            context_parts.append("\n### 【知識圖譜關聯事實 (Graph Facts)】")
            for fact in graph_facts:
                context_parts.append(f"- {fact}")

        full_context = "\n".join(context_parts) if context_parts else "（目前主題尚無特定背景文檔）"

        system_prompt = f"""你是一個精準的知識庫問答助手。目前處理的主題領域為：【{topic}】。
請依據下方提供的背景知識回答使用者的問題。若有知識圖譜的關聯推論，請明確指出。嚴格使用繁體中文。

【背景知識】
{full_context}

使用者問題：{question}
請提供清晰、條理分明的解答：
"""
        response = self._generate_with_retry(contents=system_prompt)

        return {
            "answer": response.text,
            "topic": topic,
            "retrieved_chunks": retrieved_chunks,
            "graph_facts": graph_facts,
            "nodes_count": kg.graph.number_of_nodes(),
            "edges_count": kg.graph.number_of_edges(),
        }
