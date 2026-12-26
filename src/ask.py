import os, sys, json
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from citation_rag_res_schema import RAGResponse

load_dotenv()
if len(sys.argv) < 2:
    sys.exit('Usage: uv run src/ask.py "your question"')

question = " ".join(sys.argv[1:])
client = genai.Client()

def embed(text, task):
    res = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(task_type=task),
    )
    return res.embeddings[0].values

# 1. Load or build index (v1: 400 chars, 100 overlap + filename)
if os.path.exists("vector_store.json"):
    index = json.load(open("vector_store.json", encoding="utf-8"))
else:
    index = []
    for fname in sorted(os.listdir("docs")):
        if not fname.endswith((".txt", ".md")):
            continue
        text = open(os.path.join("docs", fname), encoding="utf-8").read().strip()
        for i, start in enumerate(range(0, len(text), 300)):
            chunk = text[start : start + 400]
            index.append({
                "chunk_id": f"{fname}_chunk_{i}",
                "source_file": fname,
                "text": chunk,
                "embedding": embed(f"Source: {fname}\n{chunk}", "RETRIEVAL_DOCUMENT"),
            })
    json.dump(index, open("vector_store.json", "w", encoding="utf-8"))

# 2. Retrieve top 5 chunks
q_vec = embed(question, "RETRIEVAL_QUERY")
top5 = sorted(index, key=lambda c: np.dot(q_vec, c["embedding"]), reverse=True)[:5]

# 3. Ask Gemini (with automatic fallback on 503 overload)
context = "\n\n".join(f"[{c['source_file']} | {c['chunk_id']}]\n{c['text']}" for c in top5)
cfg = types.GenerateContentConfig(
    system_instruction="Answer ONLY using context. If missing, say 'I don't know.' with empty citations. Cite source_file and chunk_id.",
    response_mime_type="application/json",
    response_schema=RAGResponse,
    temperature=0.0,
)

for model_name in ["gemini-3.5-flash-lite", "gemini-2.5-flash"]:
    try:
        res = client.models.generate_content(
            model=model_name,
            contents=f"Context:\n{context}\nQuestion: {question}",
            config=cfg,
        )
        break
    except Exception as e:
        if "503" in str(e) or "UNAVAILABLE" in str(e):
            continue
        raise

result = RAGResponse.model_validate_json(res.text)

# 4. Print result
print("\n=== ANSWER ===\n" + result.answer + "\n\n=== CITATIONS ===")
print("\n".join(f"- {c.source_file} ({c.chunk_id})" for c in result.citations) or "None (Refusal)")
