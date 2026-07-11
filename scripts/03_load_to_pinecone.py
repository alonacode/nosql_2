"""
03_load_to_pinecone.py
Створює індекс arxiv-papers у Pinecone та завантажує в нього ембеддинги і метадані.
"""

import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200  # Pinecone рекомендує батчі до 200 векторів
CLOUD = "aws"
REGION = "us-east-1"  # безкоштовний тір Starter доступний саме в цьому регіоні

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# 1. Створюємо індекс (якщо не існує) і підключаємось
existing_indexes = [idx["name"] for idx in pc.list_indexes()]

if INDEX_NAME not in existing_indexes:
    print(f"Створюємо індекс '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",  # рекомендована метрика для нормалізованих ембеддингів
        spec=ServerlessSpec(cloud=CLOUD, region=REGION),
    )
    # Чекаємо, поки індекс стане готовим
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)
else:
    print(f"Індекс '{INDEX_NAME}' вже існує, підключаємось.")

index = pc.Index(INDEX_NAME)

# 2. Завантажуємо дані
df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
embeddings = np.load(INPUT_EMBEDDINGS)

assert len(df) == embeddings.shape[0], "Кількість записів і ембеддингів не збігається!"
print(f"Завантажено {len(df)} записів та ембеддингів розмірності {embeddings.shape[1]}")


def build_vector(i: int, row: pd.Series, vector: np.ndarray) -> dict:
    return {
        "id": f"paper_{i}",
        "values": vector.tolist(),
        "metadata": {
            "arxiv_id": row["id"],
            "title": row["title"][:500],
            "abstract": row["abstract"][:500],
            "authors": row["authors"][:200],
            "year": int(row["year"]),
            "category": row["category"],
        },
    }


# 3-4. Формуємо і завантажуємо батчами
total = len(df)
for start in tqdm(range(0, total, BATCH_SIZE), desc="Завантаження в Pinecone"):
    end = min(start + BATCH_SIZE, total)
    batch = [
        build_vector(i, df.iloc[i], embeddings[i])
        for i in range(start, end)
    ]
    index.upsert(vectors=batch)

# 5. Підсумкова статистика
stats = index.describe_index_stats()
print(f"\nЗагальна кількість векторів в індексі: {stats['total_vector_count']}")
