import json
import os
import re
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

EMBED_MODEL = "text-embedding-004"  # match the exact model used in your ask.py
VECTOR_STORE_PATH = "vector_store.json"
GOLDEN_PATH = "golden.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def embed_query(text: str) -> np.ndarray:
    res = client.models.embed_content(model=EMBED_MODEL, contents=text)
    vec = np.array(res.embeddings[0].values, dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-10)


def keyword_overlap_score(query: str, chunk_text: str) -> float:
    q_tokens = set(re.findall(r"\w+", query.lower()))
    c_tokens = set(re.findall(r"\w+", chunk_text.lower()))
    if not q_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens)


def retrieve_top_k(query: str, store: list, k: int = 5, mode: str = "v0"):
    q_vec = embed_query(query)
    scored = []
    for item in store:
        c_vec = np.array(item["embedding"], dtype=np.float32)
        c_vec = c_vec / (np.linalg.norm(c_vec) + 1e-10)
        cos_sim = float(np.dot(q_vec, c_vec))

        if mode == "v0":
            score = cos_sim
        else:
            # v1 change: Hybrid retrieval (80% semantic cosine + 20% lexical keyword overlap)
            kw_sim = keyword_overlap_score(query, item["text"])
            score = 0.8 * cos_sim + 0.2 * kw_sim

        scored.append((score, item["source_file"], item["chunk_id"]))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


def evaluate(mode: str = "v0", refusal_threshold: float = 0.55):
    store = load_json(VECTOR_STORE_PATH)
    golden = load_json(GOLDEN_PATH)

    by_type = {}
    all_recalls = []

    for row in golden:
        q = row["question"]
        q_type = row.get("question_type", "unknown")
        expected = set(row.get("expected_sources", row.get("source_files", [])))

        top5 = retrieve_top_k(q, store, k=5, mode=mode)
        top_score = top5[0][0]
        retrieved_files = {f for _, f, _ in top5}

        if len(expected) == 0:
            # Unanswerable question: correct if top score is below refusal threshold
            recall = 1.0 if top_score < refusal_threshold else 0.0
        else:
            hits = len(expected & retrieved_files)
            recall = hits / len(expected)

        all_recalls.append(recall)
        by_type.setdefault(q_type, []).append(recall)

    print(f"\n=== {mode.upper()} RETRIEVAL EVAL (Recall@5) ===")
    print(f"Overall Recall@5: {np.mean(all_recalls):.3f} ({len(all_recalls)} questions)")
    for t, vals in by_type.items():
        print(f"  - {t}: {np.mean(vals):.3f} ({len(vals)} questions)")


if __name__ == "__main__":
    evaluate(mode="v0")
    evaluate(mode="v1")
