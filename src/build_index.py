"""Split complaints into chunks, embed them and save a FAISS index.

Run from the project folder:  python -m src.build_index
"""
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from fastembed import TextEmbedding

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DATA = Path("data/filtered_complaints.csv")
STORE = Path("vector_store")
PER_PRODUCT = 1500  # equal samples, so credit cards don't drown out the other products
CHUNK_WORDS, OVERLAP = 80, 15  # MiniLM only reads the start of a long text


def split_words(text, size=CHUNK_WORDS, overlap=OVERLAP):
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def make_chunks(df):
    keep = ["complaint_id", "product", "issue", "company", "date"]
    df = df.assign(chunk=df["narrative"].map(split_words)).explode("chunk")
    return df[keep + ["chunk"]].reset_index(drop=True)


def main():
    df = pd.read_csv(DATA, dtype=str).sample(frac=1, random_state=42)
    chunks = make_chunks(df.groupby("product").head(PER_PRODUCT))
    print(f"Embedding {len(chunks):,} chunks...", flush=True)
    vectors = np.array(list(TextEmbedding(MODEL).embed(chunks["chunk"], batch_size=32)), "float32")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product of unit vectors = cosine
    index.add(vectors)
    STORE.mkdir(exist_ok=True)
    faiss.write_index(index, str(STORE / "complaints.index"))
    chunks.to_parquet(STORE / "chunks.parquet", index=False)
    print(chunks.groupby("product")["complaint_id"].nunique().to_string())


if __name__ == "__main__":
    main()
