# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/graph_rag.py
import json
import os
import re
import uuid
from typing import Any, Dict, List, Set, Tuple
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
import networkx as nx

load_dotenv(override=True)


class KnowledgeGraph:
    """輕量本機知識圖譜 (使用 NetworkX)"""

    def __init__(self, storage_path: str = "./graph_db.json"):
        self.storage_path = storage_path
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
            # 支援部分模糊匹配圖譜節點
            matched_nodes = [
                n for n in self.graph.nodes() if entity in n or n in entity
            ]
            for start_node in matched_nodes:
                # 遍歷相鄰出邊與入邊 (1-hop)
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
            "nodes": list(self.graph.nodes()),
            "edges": [
                {"source": u, "target": v, "relation": d.get("relation", "")}
                for u, v, d in self.graph.edges(data=True)
            ],
        }
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self) -> None:
        """載入既有圖譜資料"""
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
    """整合向量檢索 (Vector Search) 與知識圖譜 (GraphRAG) 的檢索管線"""

    def __init__(self, db_path: str = "./knowledge_db"):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.chat_model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
        self.embed_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")

        self.client = genai.Client(api_key=self.api_key)
        self.kg = KnowledgeGraph(storage_path="./knowledge_graph.json")

        # 初始化向量庫
        os.makedirs(db_path, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name="knowledge_chunks",
            metadata={"hnsw:space": "cosine"},
        )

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
        """簡單高效的段落切塊"""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        for p in paragraphs:
            if len(p) <= chunk_size:
                chunks.append(p)
            else:
                for i in range(0, len(p), chunk_size):
                    chunks.append(p[i : i + chunk_size])
        return chunks

    def _generate_with_retry(self, contents: Any, config: Any = None, max_retries: int = 3):
        """處理 Google API 503 暫態過載之指數退避重試 (Exponential Backoff)"""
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

    def extract_triplets(self, text: str) -> List[Dict[str, str]]:
        """利用 Gemini 3.6 Flash 結構化提取實體三元組 (Triplets)"""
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

    def ingest_document(self, text: str, doc_name: str = "doc") -> Dict[str, int]:
        """匯入知識文檔：同時完成向量索引與知識圖譜構建"""
        chunks = self._split_text(text)
        new_triplets_count = 0

        for idx, chunk in enumerate(chunks):
            # 1. 存入 Chroma 向量庫
            chunk_id = f"{doc_name}_chunk_{idx}_{uuid.uuid4().hex[:6]}"
            emb = self._get_embedding(chunk)
            self.collection.add(
                ids=[chunk_id],
                embeddings=[emb],
                documents=[chunk],
                metadatas=[{"doc_name": doc_name, "chunk_index": idx}],
            )

            # 2. 提取三元組並加入圖譜
            triplets = self.extract_triplets(chunk)
            for t in triplets:
                if t.get("source") and t.get("relation") and t.get("target"):
                    self.kg.add_triplet(t["source"], t["relation"], t["target"])
                    new_triplets_count += 1

        self.kg.save()
        return {"chunks": len(chunks), "triplets": new_triplets_count}

    def query(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """GraphRAG 混合問答：向量檢索 + 圖譜遍歷關聯 facts"""
        # 1. 向量相似度檢索
        q_emb = self._get_embedding(question)
        search_res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=min(top_k, max(1, self.collection.count())),
            include=["documents"],
        )
        retrieved_chunks = search_res["documents"][0] if search_res["documents"] else []

        # 2. 提取問題中的潛在關鍵實體並遍歷知識圖譜
        candidate_entities = [w for w in re.split(r"[\s,，、？?與和的]", question) if len(w) >= 2]
        graph_facts = self.kg.get_related_facts(candidate_entities)

        # 3. 組裝 Context
        context_parts = []
        if retrieved_chunks:
            context_parts.append("### 【相關文檔段落 (Vector Chunks)】")
            for i, chunk in enumerate(retrieved_chunks, 1):
                context_parts.append(f"{i}. {chunk}")

        if graph_facts:
            context_parts.append("\n### 【知識圖譜關聯事實 (Graph Facts)】")
            for fact in graph_facts:
                context_parts.append(f"- {fact}")

        full_context = "\n".join(context_parts)

        # 4. 生成最終回答
        system_prompt = f"""你是一個精準的知識庫問答助手。
請依據下方提供的「相關文檔段落」與「知識圖譜關聯事實」來回答使用者的問題。
若有圖譜中的推論關係，請明確指出。嚴格使用繁體中文。

【背景知識】
{full_context}

使用者問題：{question}
請提供清晰、條理分明的解答：
"""
        response = self._generate_with_retry(
            contents=system_prompt,
        )

        return {
            "answer": response.text,
            "retrieved_chunks": retrieved_chunks,
            "graph_facts": graph_facts,
            "nodes_count": self.kg.graph.number_of_nodes(),
            "edges_count": self.kg.graph.number_of_edges(),
        }
