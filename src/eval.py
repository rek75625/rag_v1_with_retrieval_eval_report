import json
import re
import time
import numpy as np
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client()

EMBED_MODEL = "gemini-embedding-001"
VECTOR_STORE_PATH = "vector_store.json"
GOLDEN_PATH = "golden.json"
REPORT_PATH = "eval_report.txt"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def embed_all_queries(questions: list[str]) -> list[np.ndarray]:
    for attempt in range(3):
        try:
            res = client.models.embed_content(model=EMBED_MODEL, contents=questions)
            vectors = []
            for emb in res.embeddings:
                vec = np.array(emb.values, dtype=np.float32)
                vectors.append(vec / (np.linalg.norm(vec) + 1e-10))
            return vectors
        except Exception as e:
            if attempt == 2:
                raise
            print(f"Connection hiccup ({e}), retrying in 2s...")
            time.sleep(2)


def keyword_overlap_score(query: str, chunk_text: str) -> float:
    q_tokens = set(re.findall(r"\w+", query.lower()))
    c_tokens = set(re.findall(r"\w+", chunk_text.lower()))
    if not q_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens)


def retrieve_top_k(query: str, q_vec: np.ndarray, store: list, k: int = 5, mode: str = "v0"):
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


def evaluate(golden: list, query_vectors: list[np.ndarray], store: list, mode: str = "v0", refusal_threshold: float = 0.55):
    by_type = {}
    all_recalls = []
    details = []

    for idx, (row, q_vec) in enumerate(zip(golden, query_vectors), start=1):
        q = row["question"]
        q_type = row.get("question_type") or row.get("type") or "unspecified"
        expected = set(row.get("expected_sources", row.get("source_files", [])))

        top5 = retrieve_top_k(q, q_vec, store, k=5, mode=mode)
        top_score = top5[0][0]
        retrieved_files = {f for _, f, _ in top5}

        if len(expected) == 0:
            recall = 1.0 if top_score < refusal_threshold else 0.0
        else:
            hits = len(expected & retrieved_files)
            recall = hits / len(expected)

        all_recalls.append(recall)
        by_type.setdefault(q_type, []).append(recall)
        details.append((idx, q_type, q, recall, top_score, sorted(expected), sorted(retrieved_files)))

    return float(np.mean(all_recalls)), {k: float(np.mean(v)) for k, v in by_type.items()}, details


if __name__ == "__main__":
    store = load_json(VECTOR_STORE_PATH)
    golden = load_json(GOLDEN_PATH)
    questions = [row["question"] for row in golden]

    print(f"Embedding {len(questions)} golden questions in 1 batch...")
    query_vectors = embed_all_queries(questions)

    v0_overall, v0_by_type, v0_details = evaluate(golden, query_vectors, store, mode="v0")
    v1_overall, v1_by_type, v1_details = evaluate(golden, query_vectors, store, mode="v1")

    lines = [
        "====================================================",
        "RETRIEVAL EVALUATION REPORT (v0 vs v1 - Recall@5)",
        "====================================================",
        f"Total Golden Questions: {len(golden)}",
        "v0 Strategy: Dense cosine similarity only (gemini-embedding-001)",
        "v1 Strategy: Hybrid scoring (0.80 * cosine similarity + 0.20 * keyword overlap)",
        "",
        f"Overall Recall@5 (v0): {v0_overall:.3f}",
        f"Overall Recall@5 (v1): {v1_overall:.3f}",
        f"Net Improvement:       {v1_overall - v0_overall:+.3f}",
        "",
        "Recall@5 by Question Type:",
    ]

    for q_type in v0_by_type:
        r0 = v0_by_type[q_type]
        r1 = v1_by_type.get(q_type, 0.0)
        lines.append(f"  - {q_type:<22} v0: {r0:.3f} | v1: {r1:.3f} ({r1 - r0:+.3f})")

    lines.append("\nPer-Question Comparison (Changed Questions):")
    for (idx, q_type, q, r0, s0, exp, ret0), (_, _, _, r1, s1, _, ret1) in zip(v0_details, v1_details):
        if r0 != r1:
            lines.append(f"  [Q{idx} - {q_type}] {q}")
            lines.append(f"    Expected: {exp}")
            lines.append(f"    v0 Recall@5: {r0:.2f} (top_score={s0:.3f}, retrieved={ret0})")
            lines.append(f"    v1 Recall@5: {r1:.2f} (top_score={s1:.3f}, retrieved={ret1})")

    report_text = "\n".join(lines)
    print("\n" + report_text)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(f"\nSaved report to {REPORT_PATH}")




# import json
# import re
# import time
# import numpy as np
# from dotenv import load_dotenv
# from google import genai

# load_dotenv()
# client = genai.Client()

# EMBED_MODEL = "gemini-embedding-001"
# VECTOR_STORE_PATH = "vector_store.json"
# GOLDEN_PATH = "golden.json"


# def load_json(path):
#     with open(path, "r", encoding="utf-8") as f:
#         return json.load(f)


# def embed_all_queries(questions: list[str]) -> list[np.ndarray]:
#     for attempt in range(3):
#         try:
#             res = client.models.embed_content(model=EMBED_MODEL, contents=questions)
#             vectors = []
#             for emb in res.embeddings:
#                 vec = np.array(emb.values, dtype=np.float32)
#                 vectors.append(vec / (np.linalg.norm(vec) + 1e-10))
#             return vectors
#         except Exception as e:
#             if attempt == 2:
#                 raise
#             print(f"Connection hiccup ({e}), retrying in 2s...")
#             time.sleep(2)


# def keyword_overlap_score(query: str, chunk_text: str) -> float:
#     q_tokens = set(re.findall(r"\w+", query.lower()))
#     c_tokens = set(re.findall(r"\w+", chunk_text.lower()))
#     if not q_tokens:
#         return 0.0
#     return len(q_tokens & c_tokens) / len(q_tokens)


# def retrieve_top_k(query: str, q_vec: np.ndarray, store: list, k: int = 5, mode: str = "v0"):
#     scored = []
#     for item in store:
#         c_vec = np.array(item["embedding"], dtype=np.float32)
#         c_vec = c_vec / (np.linalg.norm(c_vec) + 1e-10)
#         cos_sim = float(np.dot(q_vec, c_vec))

#         if mode == "v0":
#             score = cos_sim
#         else:
#             # v1 change: Hybrid retrieval (80% semantic cosine + 20% lexical keyword overlap)
#             kw_sim = keyword_overlap_score(query, item["text"])
#             score = 0.8 * cos_sim + 0.2 * kw_sim

#         scored.append((score, item["source_file"], item["chunk_id"]))

#     scored.sort(key=lambda x: x[0], reverse=True)
#     return scored[:k]


# def evaluate(golden: list, query_vectors: list[np.ndarray], store: list, mode: str = "v0", refusal_threshold: float = 0.55):
#     by_type = {}
#     all_recalls = []

#     for row, q_vec in zip(golden, query_vectors):
#         q = row["question"]
#         q_type = row.get("question_type", "unknown")
#         expected = set(row.get("expected_sources", row.get("source_files", [])))

#         top5 = retrieve_top_k(q, q_vec, store, k=5, mode=mode)
#         top_score = top5[0][0]
#         retrieved_files = {f for _, f, _ in top5}

#         if len(expected) == 0:
#             recall = 1.0 if top_score < refusal_threshold else 0.0
#         else:
#             hits = len(expected & retrieved_files)
#             recall = hits / len(expected)

#         all_recalls.append(recall)
#         by_type.setdefault(q_type, []).append(recall)

#     print(f"\n=== {mode.upper()} RETRIEVAL EVAL (Recall@5) ===")
#     print(f"Overall Recall@5: {np.mean(all_recalls):.3f} ({len(all_recalls)} questions)")
#     for t, vals in by_type.items():
#         print(f"  - {t}: {np.mean(vals):.3f} ({len(vals)} questions)")


# if __name__ == "__main__":
#     store = load_json(VECTOR_STORE_PATH)
#     golden = load_json(GOLDEN_PATH)
#     questions = [row["question"] for row in golden]

#     print(f"Embedding {len(questions)} golden questions in 1 batch...")
#     query_vectors = embed_all_queries(questions)

#     evaluate(golden, query_vectors, store, mode="v0")
#     evaluate(golden, query_vectors, store, mode="v1")

