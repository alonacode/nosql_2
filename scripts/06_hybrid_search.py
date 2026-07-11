"""
06_hybrid_search.py
Гібридний пошук: BM25 (локально) + векторний пошук (Pinecone),
об'єднані через Reciprocal Rank Fusion (RRF).
"""

import os
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати
RRF_K = 60   # стандартне значення параметра k у RRF

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def tokenize(text: str) -> list:
    return re.findall(r"\w+", text.lower())


# ---------- 1. Локальний BM25-індекс за title + abstract ----------
corpus_texts = (df["title"].astype(str) + " " + df["abstract"].astype(str)).tolist()
tokenized_corpus = [tokenize(t) for t in corpus_texts]
bm25 = BM25Okapi(tokenized_corpus)


def search_bm25(query: str, top_k: int = TOP_K):
    """Повертає список (row_index, score), відсортований за спаданням score."""
    scores = bm25.get_scores(tokenize(query))
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in top_idx]


# ---------- 2. Векторний пошук через Pinecone ----------
def search_vector(query: str, top_k: int = TOP_K):
    """Повертає список (arxiv_id, score) із Pinecone."""
    vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()
    result = index.query(vector=vec, top_k=top_k, include_metadata=True)
    return [(m["metadata"]["arxiv_id"], m["score"]) for m in result["matches"]]


# Мапа arxiv_id -> row index в df, потрібна для об'єднання результатів BM25/вектор
id_to_row = {row["id"]: i for i, row in df.iterrows()}


def bm25_results_as_ids(query: str, top_k: int = TOP_K):
    """BM25 повертає індекси рядків df; конвертуємо в arxiv_id для уніфікації з вектором."""
    raw = search_bm25(query, top_k)
    return [(df.iloc[i]["id"], score) for i, score in raw]


# ---------- 3. Reciprocal Rank Fusion ----------
def rrf_fuse(ranked_lists: list, k: int = RRF_K, top_k: int = TOP_K):
    """
    ranked_lists: список списків [(doc_id, score), ...], впорядкованих за релевантністю.
    RRF-скор документа = сума 1 / (k + rank) за всіма списками, де він зустрічається
    (rank рахується з 1).
    """
    rrf_scores = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]


def print_results(title: str, ranked, score_label: str = "score"):
    print(f"\n--- {title} ---")
    for rank, (doc_id, score) in enumerate(ranked, start=1):
        row = df.loc[id_to_row[doc_id]]
        print(f"{rank}. [{score_label}={score:.4f}] {row['title']} "
              f"({row['category']}, {row['year']})")


def hybrid_search(query: str, top_k: int = 5):
    bm25_res = bm25_results_as_ids(query, TOP_K)
    vec_res = search_vector(query, TOP_K)
    fused = rrf_fuse([bm25_res, vec_res], k=RRF_K, top_k=top_k)

    print(f"\n########## Запит: '{query}' ##########")
    print_results("Топ-5 BM25", bm25_res[:top_k])
    print_results("Топ-5 Векторний пошук (Pinecone)", vec_res[:top_k])
    print_results("Топ-5 Гібридний (RRF)", fused, score_label="rrf")

    return bm25_res[:top_k], vec_res[:top_k], fused


# ---------- 5. Три тестові запити ----------
test_queries = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
]

all_results = {}
for q in test_queries:
    all_results[q] = hybrid_search(q, top_k=5)

# ---------- Демонстрація впливу параметра k в RRF ----------
print("\n\n=== Вплив параметра k в RRF (k=60 vs k=1) ===")
sample_query = test_queries[0]
bm25_res = bm25_results_as_ids(sample_query, TOP_K)
vec_res = search_vector(sample_query, TOP_K)

for k_value in [1, 60]:
    fused = rrf_fuse([bm25_res, vec_res], k=k_value, top_k=5)
    print_results(f"RRF з k={k_value} для '{sample_query}'", fused, score_label="rrf")
