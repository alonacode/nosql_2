"""
02_embed.py
Генерує ембеддинги (title + " [SEP] " + abstract) за допомогою allenai/specter2_base.
"""

import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def main():
    df = pd.read_parquet(INPUT_FILE)
    print(f"Завантажено записів: {len(df)}")

    texts = (df["title"].astype(str) + " [SEP] " + df["abstract"].astype(str)).tolist()

    print(f"Завантажуємо модель {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print(f"\nОброблено текстів: {embeddings.shape[0]}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.4f}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"\nЗбережено в {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
