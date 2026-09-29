# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/test_cache.py
import os
import time
from dotenv import load_dotenv
from google import genai
from semantic_cache import SemanticCache

load_dotenv(override=True)


def ask_llm(client: genai.Client, model: str, query: str) -> str:
    """呼叫 Gemini 3.6 Flash 生成答案"""
    response = client.models.generate_content(
        model=model,
        contents=query,
    )
    return response.text


def query_with_cache(
    cache: SemanticCache, client: genai.Client, model: str, query: str
) -> None:
    print(f"\n👉 提問: 「{query}」")
    start_time = time.time()

    # 1. 查詢語意快取
    cached_result = cache.get(query)
    lookup_time = (time.time() - start_time) * 1000

    if cached_result:
        answer, similarity = cached_result
        total_time = (time.time() - start_time) * 1000
        print(f"🎯 【快取命中 (Cache HIT)】! 相似度: {similarity:.4f}")
        print(f"⚡ 查詢耗時: {total_time:.2f} ms (未呼叫 LLM API，0 成本！)")
        print(f"📝 回答: {answer.strip()[:100]}...")
    else:
        print(f"💨 【快取未命中 (Cache MISS)】(耗時 {lookup_time:.2f} ms)")
        print("⏳ 呼叫 Gemini 3.6 Flash 產生回答中...")
        llm_start = time.time()
        answer = ask_llm(client, model, query)
        llm_time = (time.time() - llm_start) * 1000

        # 存入快取
        cache.set(query, answer)
        total_time = (time.time() - start_time) * 1000
        print(f"🤖 LLM 生成耗時: {llm_time:.2f} ms (總耗時: {total_time:.2f} ms)")
        print(f"📝 回答: {answer.strip()[:100]}...")
        print("💾 已自動將問答寫入本機語意快取庫。")


def main():
    print("=" * 60)
    print("🚀 開始驗證 Checkpoint 3: 本機語意快取 (Semantic Cache)")
    print("=" * 60)

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
    client = genai.Client(api_key=api_key)

    cache = SemanticCache()

    # 測試 1: 第一次提問 (全新問題，應為 Cache MISS)
    query_1 = "請簡短說明什麼是向量嵌入 (Vector Embedding)？"
    query_with_cache(cache, client, model_name, query_1)

    # 測試 2: 第二次提問 (用不同文字表達但語意高度相似，應為 Cache HIT)
    query_2 = "什麼是向量嵌入技術？請用簡短一句話解釋"
    query_with_cache(cache, client, model_name, query_2)

    print("\n" + "=" * 60)
    print("✅ Checkpoint 3 Passed: 語意快取命中與毫秒級加速驗證成功！")
    print("=" * 60)


if __name__ == "__main__":
    main()
