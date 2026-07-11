"""
04_search.py
Семантичний пошук по індексу Pinecone (з фільтрами) +
порівняння метрик cosine / dot / L2 на локальних ембеддингах.
"""

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract


def encode_query(query: str) -> list:
    """Кодує текстовий запит в ембеддинг (нормалізований, як і корпус)."""
    vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    return vec.tolist()


def print_matches(matches, title: str):
    print(f"\n=== {title} ===")
    for rank, m in enumerate(matches, start=1):
        md = m["metadata"]
        print(f"{rank}. [{m['score']:.4f}] {md['title']} "
              f"({md['category']}, {md['year']})")
        print(f"    {md['abstract'][:200]}...")


# 3. Чистий семантичний пошук
query = "teaching machines to recognize objects in pictures"
query_vec = encode_query(query)

result = index.query(vector=query_vec, top_k=TOP_K, include_metadata=True)
print_matches(result["matches"], f"Семантичний пошук: '{query}'")

# 4. Пошук з фільтрацією
# Приклад A: reinforcement learning, останні 5 років, категорія cs.LG
query_a = "reinforcement learning agents"
vec_a = encode_query(query_a)
result_a = index.query(
    vector=vec_a,
    top_k=TOP_K,
    include_metadata=True,
    filter={
        "category": {"$eq": "cs.LG"},
        "year": {"$gte": 2019},
    },
)
print_matches(result_a["matches"], f"Приклад A (RL, cs.LG, >=2019): '{query_a}'")

# Приклад B: старі статті (до 2015), будь-яка категорія
query_b = "reinforcement learning agents"
vec_b = encode_query(query_b)
result_b = index.query(
    vector=vec_b,
    top_k=TOP_K,
    include_metadata=True,
    filter={"year": {"$lt": 2015}},
)
print_matches(result_b["matches"], f"Приклад B (до 2015, будь-яка категорія): '{query_b}'")

print("\n--- Порівняння A і B ---")
print("Приклад A обмежує видачу свіжими статтями конкретної підобласті ML, тому")
print("результати відображають сучасну термінологію (deep RL, policy gradients тощо).")
print("Приклад B шукає серед старіших робіт без обмеження категорії, тому можуть")
print("з'явитися суміжні напрямки (control theory, robotics), що використовували")
print("термін 'reinforcement learning' ще до буму deep learning.")

# 5. Порівняння метрик на локальних ембеддингах
embeddings = np.load("embeddings/embeddings.npy")
query_vec_np = np.array(encode_query(query))

# Cosine similarity (для нормалізованих векторів = dot product,
# але рахуємо явно для наочності)
norms = np.linalg.norm(embeddings, axis=1)
cosine_sim = (embeddings @ query_vec_np) / (norms * np.linalg.norm(query_vec_np))

# Dot product
dot_product = embeddings @ query_vec_np

# L2 distance (менше = ближче, тому сортуємо за зростанням)
l2_dist = np.linalg.norm(embeddings - query_vec_np, axis=1)


def top5_by(scores: np.ndarray, ascending: bool = False):
    order = np.argsort(scores)
    if not ascending:
        order = order[::-1]
    return order[:5]


print("\n=== Порівняння метрик для запиту: '{}' ===".format(query))

for name, scores, ascending in [
    ("Cosine similarity", cosine_sim, False),
    ("Dot product", dot_product, False),
    ("L2 distance", l2_dist, True),
]:
    idxs = top5_by(scores, ascending=ascending)
    print(f"\n--- Топ-5 за {name} ---")
    for rank, i in enumerate(idxs, start=1):
        row = df.iloc[i]
        print(f"{rank}. [{scores[i]:.4f}] {row['title']} ({row['category']}, {row['year']})")

cosine_top5 = set(top5_by(cosine_sim, ascending=False))
dot_top5 = set(top5_by(dot_product, ascending=False))
l2_top5 = set(top5_by(l2_dist, ascending=True))

print(f"\nCosine top-5 == Dot product top-5: {cosine_top5 == dot_top5}")
print(f"L2 top-5 == Cosine top-5: {l2_top5 == cosine_top5}")
