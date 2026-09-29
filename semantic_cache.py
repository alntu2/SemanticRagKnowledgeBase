# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/semantic_cache.py
import os
import time
import uuid
from typing import Optional, Tuple
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)


class SemanticCache:
    """本機輕量語意快取 (Semantic Cache)
    使用 Google text-embedding-004 產生嵌入向量，並由 ChromaDB 本地持久化儲存。
    """

    def __init__(
        self,
        db_path: str = "./cache_db",
        collection_name: str = "query_cache",
        similarity_threshold: Optional[float] = None,
    ):
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")
        self.threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else float(os.getenv("SIMILARITY_THRESHOLD", "0.88"))
        )

        # 初始化 Google GenAI 客戶端
        self.client = genai.Client(api_key=self.api_key)

        # 初始化本地 ChromaDB 持久化客戶端 (使用餘弦相似度空間)
        os.makedirs(db_path, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # 使用 Cosine 距離空間
        )

    def get_embedding(self, text: str) -> list[float]:
        """呼叫 Gemini Embedding API 取得文字向量 (100% 免費配額)"""
        result = self.client.models.embed_content(
            model=self.embedding_model,
            contents=text,
        )
        # 兼容不同版本回傳結構
        if hasattr(result, "embedding") and hasattr(result.embedding, "values"):
            return result.embedding.values
        elif hasattr(result, "embeddings") and len(result.embeddings) > 0:
            return result.embeddings[0].values
        raise ValueError("無法從 API 回應解析嵌入向量")

    def get(self, query: str) -> Optional[Tuple[str, float]]:
        """查詢快取：若最高相似度 >= 閾值則返回 (answer, similarity_score)，否則返回 None"""
        if self.collection.count() == 0:
            return None

        query_vector = self.get_embedding(query)
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=1,
            include=["metadatas", "distances", "documents"],
        )

        if not results["distances"] or len(results["distances"][0]) == 0:
            return None

        # Chroma 在 cosine 空間下回傳 distance = 1 - cosine_similarity
        distance = results["distances"][0][0]
        similarity = 1.0 - distance

        if similarity >= self.threshold:
            answer = results["metadatas"][0][0].get("answer", "")
            return answer, similarity

        return None

    def set(self, query: str, answer: str) -> None:
        """將新問答存入語意快取"""
        query_vector = self.get_embedding(query)
        record_id = str(uuid.uuid4())
        self.collection.add(
            ids=[record_id],
            embeddings=[query_vector],
            documents=[query],
            metadatas=[
                {
                    "answer": answer,
                    "created_at": time.time(),
                }
            ],
        )

    def count(self) -> int:
        """獲取目前快取總筆數"""
        return self.collection.count()

    def clear(self) -> None:
        """清空快取集合"""
        self.chroma_client.delete_collection(self.collection.name)
        self.collection = self.chroma_client.get_or_create_collection(
            name="query_cache",
            metadata={"hnsw:space": "cosine"},
        )
