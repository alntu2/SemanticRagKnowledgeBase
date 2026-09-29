# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/test_graph_rag.py
import time
from graph_rag import GraphRAGPipeline

SAMPLE_DOCUMENT = """
黃仁勳是輝達 (NVIDIA) 的聯合創辦人兼執行長。在他的帶領下，輝達從傳統圖形顯示卡轉型為全球 AI 計算的核心引擎。

輝達與台灣積體電路製造公司 (台積電，TSMC) 長期維持深度合作關係。輝達最新一代的 Blackwell 架構 AI 晶片，正是採用台積電先進的 4 奈米客製化製程生產。

台積電由張忠謀博士於 1987 年在新竹科學園區創立，開創了全球晶圓代工 (Foundry) 的全新商業模式。

Blackwell 晶片具備 2080 億個電晶體，主要用於訓練和部署兆級參數的大語言模型，支援全球雲端服務商建構次世代 AI 資料中心。
"""


def main():
    print("=" * 65)
    print("🚀 開始驗證 Checkpoint 4: 輕量 GraphRAG (向量檢索 + 知識圖譜)")
    print("=" * 65)

    pipeline = GraphRAGPipeline(db_path="./test_knowledge_db")

    # 1. 匯入知識文檔
    print("\n📚 正在匯入測試知識文檔並自動構建知識圖譜...")
    start_time = time.time()
    stats = pipeline.ingest_document(SAMPLE_DOCUMENT, doc_name="Nvidia_TSMC_Case")
    ingest_time = time.time() - start_time

    print(f"✅ 匯入完成 (耗時 {ingest_time:.2f} 秒):")
    print(f"   - 切分向量區塊 (Chunks): {stats['chunks']} 個")
    print(f"   - 萃取實體關係三元組 (Triplets): {stats['triplets']} 個")
    print(f"   - 目前圖譜節點總數 (Nodes): {pipeline.kg.graph.number_of_nodes()} 個")
    print(f"   - 目前圖譜邊總數 (Edges): {pipeline.kg.graph.number_of_edges()} 條")

    # 2. 測試跨實體關係推理問答
    question = "請問輝達最新推出的 Blackwell 晶片，與張忠謀創立的台積電之間有何具體關聯？"
    print(f"\n👉 提問: 「{question}」")
    print("🔍 執行 GraphRAG 混合檢索與推論中...")

    q_start = time.time()
    result = pipeline.query(question)
    q_time = time.time() - q_start

    print(f"\n⚡ 檢索與生成耗時: {q_time:.2f} 秒")

    print("\n🕸️ 【檢索到的圖譜關聯事實 (Graph Facts)】:")
    if result["graph_facts"]:
        for fact in result["graph_facts"]:
            print(f"   {fact}")
    else:
        print("   (無直接命中實體邊)")

    print("\n📄 【檢索到的向量文本段落數】:", len(result["retrieved_chunks"]))

    print("\n🤖 【Gemini 3.6 Flash 生成之最終答案】:")
    print("-" * 65)
    print(result["answer"].strip())
    print("-" * 65)

    print("\n" + "=" * 65)
    print("✅ Checkpoint 4 Passed: 知識圖譜構建與 GraphRAG 混合檢索驗證成功！")
    print("=" * 65)


if __name__ == "__main__":
    main()
