"""
05_chunking.py
Розбиває найдовші анотації на чанки двома стратегіями (fixed-size, semantic),
створює ембеддинги і завантажує їх у окремі індекси Pinecone.
"""

import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
N_LONGEST = 30
BATCH_SIZE = 200
CLOUD = "aws"
REGION = "us-east-1"

FIXED_CHUNK_WORDS = 60
FIXED_OVERLAP_WORDS = 15
SEMANTIC_MAX_WORDS = 60

INDEX_FIXED = "arxiv-chunks-fixed"
INDEX_SEMANTIC = "arxiv-chunks-semantic"

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")


# ---------- 1. Вибираємо 30 статей із найдовшими анотаціями ----------
df["abstract_word_count"] = df["abstract"].str.split().str.len()
long_papers = df.sort_values("abstract_word_count", ascending=False).head(N_LONGEST).reset_index(drop=True)
print(f"Вибрано {len(long_papers)} статей із найдовшими анотаціями "
      f"(від {long_papers['abstract_word_count'].min()} до {long_papers['abstract_word_count'].max()} слів)")


# ---------- 2. Стратегії chunking ----------
def fixed_size_chunks(text: str, chunk_words: int = FIXED_CHUNK_WORDS,
                       overlap_words: int = FIXED_OVERLAP_WORDS) -> list:
    """Розбиває текст на чанки фіксованої довжини (у словах) з перекриттям."""
    words = text.split()
    chunks = []
    start = 0
    step = chunk_words - overlap_words
    while start < len(words):
        chunk = words[start:start + chunk_words]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + chunk_words >= len(words):
            break
        start += step
    return chunks


def split_sentences(text: str) -> list:
    """Простий сплітер речень за розділовими знаками .?!"""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]


def semantic_chunks(text: str, max_words: int = SEMANTIC_MAX_WORDS) -> list:
    """Об'єднує цілі речення в чанк, поки не наближається до max_words."""
    sentences = split_sentences(text)
    chunks = []
    current = []
    current_len = 0
    for sent in sentences:
        sent_len = len(sent.split())
        if current and current_len + sent_len > max_words:
            chunks.append(" ".join(current))
            current = [sent]
            current_len = sent_len
        else:
            current.append(sent)
            current_len += sent_len
    if current:
        chunks.append(" ".join(current))
    return chunks


# ---------- 3. Створюємо індекси ----------
def ensure_index(name: str):
    existing = [idx["name"] for idx in pc.list_indexes()]
    if name not in existing:
        print(f"Створюємо індекс '{name}'...")
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
    return pc.Index(name)


index_fixed = ensure_index(INDEX_FIXED)
index_semantic = ensure_index(INDEX_SEMANTIC)


# ---------- 4-5. Ембеддинги і завантаження ----------
def build_and_upload(strategy_name: str, chunk_fn, target_index):
    vectors = []
    for _, row in long_papers.iterrows():
        chunks = chunk_fn(row["abstract"])
        for chunk_num, chunk_text in enumerate(chunks):
            vectors.append({
                "arxiv_id": row["id"],
                "title": row["title"],
                "chunk_text": chunk_text,
                "chunk_num": chunk_num,
                "year": int(row["year"]),
                "category": row["category"],
            })

    print(f"\n[{strategy_name}] Всього чанків: {len(vectors)}")

    texts = [v["chunk_text"] for v in vectors]
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    to_upsert = []
    for i, (meta, emb) in enumerate(zip(vectors, embeddings)):
        to_upsert.append({
            "id": f"{strategy_name}_{meta['arxiv_id']}_{meta['chunk_num']}",
            "values": emb.tolist(),
            "metadata": {
                "arxiv_id": meta["arxiv_id"],
                "title": meta["title"][:500],
                "chunk_text": meta["chunk_text"][:500],
                "chunk_num": meta["chunk_num"],
                "year": meta["year"],
                "category": meta["category"],
            },
        })

    for start in tqdm(range(0, len(to_upsert), BATCH_SIZE), desc=f"Завантаження ({strategy_name})"):
        batch = to_upsert[start:start + BATCH_SIZE]
        target_index.upsert(vectors=batch)

    return vectors


fixed_chunks_data = build_and_upload("fixed", fixed_size_chunks, index_fixed)
semantic_chunks_data = build_and_upload("semantic", semantic_chunks, index_semantic)


# ---------- 6. Пошук по чанках ----------
def search_chunks(query: str, target_index, top_k: int = 5):
    query_vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()
    result = target_index.query(vector=query_vec, top_k=top_k, include_metadata=True)
    return result["matches"]


test_queries = [
    "generative adversarial networks for image synthesis",
    "attention mechanisms in transformer architectures",
    "convergence guarantees in optimization algorithms",
]

for q in test_queries:
    print(f"\n########## Запит: '{q}' ##########")
    for name, idx in [("FIXED", index_fixed), ("SEMANTIC", index_semantic)]:
        matches = search_chunks(q, idx)
        print(f"\n--- Топ-5 ({name}) ---")
        for rank, m in enumerate(matches, start=1):
            md = m["metadata"]
            print(f"{rank}. [{m['score']:.4f}] {md['title']} (chunk #{md['chunk_num']})")
            print(f"    {md['chunk_text'][:200]}...")
