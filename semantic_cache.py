# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/semantic_cache.py
import os
import time
import uuid
from typing import Dict, List, Optional, Tuple
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)


class SemanticCache:
    """本機輕量語意快取 (支援多主題隔離 Multi-Topic Isolation)
    使用 Google gemini-embedding-2 產生嵌入向量，並由 ChromaDB 按主題分集合儲存。
    """

    def __init__(
        self,
        db_path: str = "./cache_db",
        similarity_threshold: Optional[float] = None,
    ):
        self.db_path = db_path
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")
        self.threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else float(os.getenv("SIMILARITY_THRESHOLD", "0.88"))
        )

        self.client = genai.Client(api_key=self.api_key)
        os.makedirs(db_path, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self._collections: Dict[str, chromadb.Collection] = {}

    def _get_collection(self, topic: str = "default") -> chromadb.Collection:
        """動態取得或建立特定主題的快取集合"""
        safe_topic = "".join([c if c.isalnum() else "_" for c in topic.strip()]) or "default"
        coll_name = f"cache_{safe_topic}"
        if coll_name not in self._collections:
            self._collections[coll_name] = self.chroma_client.get_or_create_collection(
                name=coll_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[coll_name]

    def get_embedding(self, text: str) -> list[float]:
        """呼叫 Gemini Embedding API 取得文字向量"""
        result = self.client.models.embed_content(
            model=self.embedding_model,
            contents=text,
        )
        if hasattr(result, "embedding") and hasattr(result.embedding, "values"):
            return result.embedding.values
        elif hasattr(result, "embeddings") and len(result.embeddings) > 0:
            return result.embeddings[0].values
        raise ValueError("無法從 API 回應解析嵌入向量")

    def get(self, query: str, topic: str = "default") -> Optional[Tuple[str, float]]:
        """查詢特定主題的快取：若相似度 >= 閾值則返回 (answer, similarity)"""
        collection = self._get_collection(topic)
        if collection.count() == 0:
            return None

        query_vector = self.get_embedding(query)
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=1,
            include=["metadatas", "distances", "documents"],
        )

        if not results["distances"] or len(results["distances"][0]) == 0:
            return None

        distance = results["distances"][0][0]
        similarity = 1.0 - distance

        if similarity >= self.threshold:
            answer = results["metadatas"][0][0].get("answer", "")
            return answer, similarity

        return None

    def set(self, query: str, answer: str, topic: str = "default") -> None:
        """將新問答寫入指定主題的語意快取"""
        collection = self._get_collection(topic)
        query_vector = self.get_embedding(query)
        record_id = str(uuid.uuid4())
        collection.add(
            ids=[record_id],
            embeddings=[query_vector],
            documents=[query],
            metadatas=[
                {
                    "answer": answer,
                    "topic": topic,
                    "created_at": time.time(),
                }
            ],
        )

    def count(self, topic: str = "default") -> int:
        """獲取指定主題的快取總筆數"""
        return self._get_collection(topic).count()

    def clear(self, topic: str = "default") -> None:
        """清空指定主題快取"""
        coll = self._get_collection(topic)
        name = coll.name
        self.chroma_client.delete_collection(name)
        if name in self._collections:
            del self._collections[name]
