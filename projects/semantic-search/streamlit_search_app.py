import re
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    QDRANT_AVAILABLE = True
except ImportError:
    QdrantClient = None
    Distance = None
    PointStruct = None
    VectorParams = None
    QDRANT_AVAILABLE = False


LABEL_MAP = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech",
}

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "news_search_app"


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def quantize_to_int8(vectors: np.ndarray) -> np.ndarray:
    # Symmetric per-row quantization.
    max_abs = np.max(np.abs(vectors), axis=1, keepdims=True) + 1e-12
    scaled = vectors / max_abs
    return np.clip(np.round(scaled * 127), -127, 127).astype(np.int8)


@st.cache_data(show_spinner=False)
def load_news(train_path: str = "train.csv", test_path: str = "test.csv", sample_size: int = 4000) -> pd.DataFrame:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    df = pd.concat([train_df, test_df], ignore_index=True)
    df = df.rename(
        columns={
            "Class Index": "label",
            "Title": "title",
            "Description": "description",
        }
    )
    df["label"] = df["label"].astype(int)
    df["category"] = df["label"].map(LABEL_MAP)
    df["text"] = (df["title"].fillna("") + " " + df["description"].fillna("")).str.strip()
    df["clean_text"] = df["text"].astype(str).apply(clean_text)
    if sample_size and sample_size < len(df):
        df = df.sample(sample_size, random_state=42).reset_index(drop=True)
    return df


@st.cache_resource(show_spinner=False)
def build_index(df: pd.DataFrame) -> Tuple[QdrantClient, SentenceTransformer]:
    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode(
        df["clean_text"].tolist(),
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    q = quantize_to_int8(vectors)
    vectors_float = q.astype(np.float32) / 127.0

    client = QdrantClient(":memory:")
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=vectors_float.shape[1], distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=int(i),
            vector=vectors_float[i].tolist(),
            payload={
                "text": df.loc[i, "text"],
                "title": df.loc[i, "title"],
                "description": df.loc[i, "description"],
                "label": int(df.loc[i, "label"]),
                "category": df.loc[i, "category"],
            },
        )
        for i in range(len(df))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return client, model


def run_qdrant_search(client: QdrantClient, query_vector: np.ndarray, top_k: int):
    """
    Compatibility wrapper across qdrant-client versions:
    - newer versions: query_points(...)
    - older versions: search(...)
    """
    vector_list = query_vector.tolist()

    if hasattr(client, "query_points"):
        result = client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector_list,
            limit=top_k,
        )
        # In newer clients, points are typically under result.points
        return result.points if hasattr(result, "points") else result

    if hasattr(client, "search"):
        return client.search(
            collection_name=COLLECTION_NAME,
            query_vector=vector_list,
            limit=top_k,
        )

    raise AttributeError(
        "Your qdrant-client version has neither `query_points` nor `search`. "
        "Please upgrade with: pip install -U qdrant-client"
    )


def main() -> None:
    st.set_page_config(page_title="Assignment 2.5 - News Search", layout="wide")
    st.title("Advanced Search App (Section 2.5)")
    st.caption("Qdrant + quantized embeddings (int8) + semantic search")
    st.info(
        "Assignment 3 RAG chatbot: run from `Assignment3` folder → "
        "`streamlit run streamlit_rag_app.py`"
    )

    if not QDRANT_AVAILABLE:
        st.error("Missing dependency: `qdrant-client`.")
        st.code("pip install qdrant-client")
        st.info("Then restart the Streamlit app.")
        st.stop()

    with st.sidebar:
        st.subheader("Configuration")
        sample_size = st.slider("Index sample size", min_value=1000, max_value=8000, value=4000, step=500)
        top_k = st.slider("Top-k results", min_value=3, max_value=15, value=5, step=1)
        st.markdown("**Embedding model**")
        st.code(EMBED_MODEL)

        st.markdown("### Evaluation metrics to report")
        st.markdown("- Precision@k")
        st.markdown("- Recall@k")
        st.markdown("- MRR")
        st.markdown("- nDCG@k")
        st.markdown("- Latency/query")

    with st.spinner("Loading data and building vector index..."):
        df = load_news(sample_size=sample_size)
        client, model = build_index(df)

    st.success(f"Indexed {len(df)} articles.")
    st.write("Class distribution:", df["category"].value_counts().to_dict())

    query = st.text_input(
        "Search query",
        value="global markets fall after inflation report",
        help="Try finance, sports, world, or science/tech queries.",
    )

    if st.button("Search", type="primary"):
        q_text = clean_text(query)
        q_vec = model.encode([q_text], normalize_embeddings=True, convert_to_numpy=True)
        q_vec = (quantize_to_int8(q_vec).astype(np.float32) / 127.0)[0]

        hits = run_qdrant_search(client, q_vec, top_k)

        st.subheader("Results")
        for rank, hit in enumerate(hits, start=1):
            payload = hit.payload
            st.markdown(f"**{rank}. {payload['title']}**")
            st.write(f"Score: `{hit.score:.4f}` | Category: `{payload['category']}`")
            st.write(payload["description"])
            st.divider()


if __name__ == "__main__":
    main()
