# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/test_api.py
import os
from dotenv import load_dotenv
from google import genai

# 強制以 .env 最新內容覆蓋環境變數 (避免抓到舊的金鑰快取)
load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

print(f"🔍 檢查使用的金鑰結尾: ...{api_key[-6:] if api_key else 'None'}")
print(f"🔍 檢查使用的模型名稱: {model_name}")

client = genai.Client(api_key=api_key)
response = client.models.generate_content(
    model=model_name,
    contents="請用繁體中文一句話介紹什麼是語意快取 (Semantic Cache)。",
)
print("\n✅ Checkpoint 2 Passed! API 回應如下：\n", response.text)
