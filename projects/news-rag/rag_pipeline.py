"""
RAG pipeline for Assignment 3: chunking, BGE embeddings, Qdrant retrieval,
Ollama generation, guardrails, and faithfulness evaluation.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

# Assignment 2 search embedding model
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "assignment3_rag_chunks"
COLLECTION_NAME_V2 = "assignment3_rag_chunks_v2"
DATA_DIR = Path(__file__).resolve().parent / "data"
QDRANT_PATH = DATA_DIR / "qdrant_db"  # notebook / scripts
QDRANT_PATH_STREAMLIT = DATA_DIR / "qdrant_db_streamlit"  # separate lock from notebook
OLLAMA_BASE = "http://localhost:11434"
DEFAULT_LLM = "phi3:mini"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 80


@dataclass
class RetrievedChunk:
    chunk_id: str
    article_id: str
    title: str
    text: str
    score: float


@dataclass
class RAGResult:
    question: str
    answer: str
    chunks: List[RetrievedChunk]
    guardrail_notes: List[str]


def load_corpus(csv_path: Optional[Path] = None) -> pd.DataFrame:
    path = csv_path or (DATA_DIR / "scraped_news.csv")
    df = pd.read_csv(path)
    required = {"article_id", "title", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Corpus missing columns: {missing}")
    return df


def chunk_articles(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Default recursive chunking strategy for news articles."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        article_id = str(row["article_id"])
        title = str(row["title"])
        chunks = splitter.split_text(str(row["text"]))
        for i, chunk in enumerate(chunks):
            if len(chunk.strip()) < 80:
                continue
            records.append(
                {
                    "chunk_id": f"{article_id}_c{i}",
                    "article_id": article_id,
                    "title": title,
                    "text": chunk.strip(),
                    "category_hint": row.get("category_hint", ""),
                }
            )
    return records


def _encode_query(model: SentenceTransformer, query: str) -> np.ndarray:
    # BGE query prefix for retrieval
    return model.encode(
        f"query: {query}",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def _encode_passage(model: SentenceTransformer, text: str) -> np.ndarray:
    return model.encode(
        f"passage: {text}",
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def close_client(client: Optional[QdrantClient]) -> None:
    """Release local Qdrant file lock so another client can open the same path."""
    if client is None:
        return
    try:
        client.close()
    except Exception:
        pass


def open_client(path: Optional[Path] = None) -> QdrantClient:
    return QdrantClient(path=str(path or QDRANT_PATH))


def open_client_safe(path: Optional[Path] = None) -> Tuple[QdrantClient, bool]:
    """Open local Qdrant. Returns (client, in_memory_fallback)."""
    target = path or QDRANT_PATH
    try:
        return QdrantClient(path=str(target)), False
    except RuntimeError as exc:
        if "already accessed" not in str(exc):
            raise
        return QdrantClient(":memory:"), True


def build_vector_store(
    chunk_records: List[Dict[str, Any]],
    client: Optional[QdrantClient] = None,
    collection_name: str = COLLECTION_NAME,
) -> Tuple[QdrantClient, SentenceTransformer]:
    """Index chunks in Qdrant. Pass an existing `client` to avoid local file-lock conflicts."""
    model = SentenceTransformer(EMBED_MODEL)
    vectors = np.vstack([_encode_passage(model, r["text"]) for r in chunk_records])
    dim = vectors.shape[1]

    qclient = client or open_client()
    if qclient.collection_exists(collection_name):
        qclient.delete_collection(collection_name)
    qclient.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=i,
            vector=vectors[i].tolist(),
            payload=chunk_records[i],
        )
        for i in range(len(chunk_records))
    ]
    qclient.upsert(collection_name=collection_name, points=points)
    return qclient, model


def retrieve(
    query: str,
    model: SentenceTransformer,
    client: QdrantClient,
    top_k: int = 4,
    collection_name: str = COLLECTION_NAME,
) -> List[RetrievedChunk]:
    q_vec = _encode_query(model, query).tolist()
    if hasattr(client, "query_points"):
        hits = client.query_points(
            collection_name=collection_name,
            query=q_vec,
            limit=top_k,
        ).points
    else:
        hits = client.search(collection_name=collection_name, query_vector=q_vec, limit=top_k)

    out: List[RetrievedChunk] = []
    for h in hits:
        p = h.payload or {}
        out.append(
            RetrievedChunk(
                chunk_id=str(p.get("chunk_id", "")),
                article_id=str(p.get("article_id", "")),
                title=str(p.get("title", "")),
                text=str(p.get("text", "")),
                score=float(h.score),
            )
        )
    return out


RAG_SYSTEM_PROMPT = """You are a careful news assistant.
Answer ONLY using the provided passages.
If the passages do not contain enough information, say "I don't have enough information in the provided sources."
Cite evidence inline using [chunk_id | article title] after each claim.
Do not invent facts, numbers, names, or quotes."""


def build_rag_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(
            f"[Passage {c.chunk_id} | {c.title}]\n{c.text}"
        )
    context = "\n\n".join(blocks)
    return (
        f"{RAG_SYSTEM_PROMPT}\n\n"
        f"### Passages\n{context}\n\n"
        f"### Question\n{question}\n\n"
        f"### Answer"
    )


def ollama_chat(
    prompt: str,
    model: str = DEFAULT_LLM,
    system: str = "Follow instructions exactly.",
    temperature: float = 0.1,
    base_url: str = OLLAMA_BASE,
) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            out = json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        return f"[Ollama unavailable: {e}. Start Ollama and pull `{model}`.]"

    msg = out.get("message") or {}
    return str(msg.get("content", "")).strip()


def generate_without_rag(question: str, llm_model: str = DEFAULT_LLM) -> str:
    prompt = (
        "Answer the question concisely.\n"
        f"Question: {question}"
    )
    return ollama_chat(prompt, model=llm_model, system="You are a helpful assistant.")


def guardrail_block_empty_retrieval(chunks: Sequence[RetrievedChunk]) -> Optional[str]:
    if not chunks:
        return "Blocked: no retrieved passages; refusing to generate a grounded answer."
    return None


def guardrail_min_retrieval_score(chunks: Sequence[RetrievedChunk], min_score: float = 0.35) -> Optional[str]:
    if chunks and max(c.score for c in chunks) < min_score:
        return (
            f"Blocked: top retrieval score {max(c.score for c in chunks):.3f} "
            f"is below threshold {min_score}."
        )
    return None


def guardrail_citation_coverage(answer: str, chunks: Sequence[RetrievedChunk]) -> Optional[str]:
    """Require at least one chunk id citation in the answer."""
    ids = [c.chunk_id for c in chunks if c.chunk_id]
    if ids and not any(cid in answer for cid in ids):
        return "Warning: answer missing inline chunk_id citations; appended source list."
    return None


def rag_answer(
    question: str,
    model: SentenceTransformer,
    client: QdrantClient,
    llm_model: str = DEFAULT_LLM,
    top_k: int = 4,
    min_score: float = 0.35,
    collection_name: str = COLLECTION_NAME,
) -> RAGResult:
    notes: List[str] = []
    chunks = retrieve(question, model, client, top_k=top_k, collection_name=collection_name)

    block = guardrail_block_empty_retrieval(chunks)
    if block:
        return RAGResult(question=question, answer=block, chunks=chunks, guardrail_notes=[block])

    block = guardrail_min_retrieval_score(chunks, min_score=min_score)
    if block:
        return RAGResult(question=question, answer=block, chunks=chunks, guardrail_notes=[block])

    prompt = build_rag_prompt(question, chunks)
    answer = ollama_chat(prompt, model=llm_model)

    cite_note = guardrail_citation_coverage(answer, chunks)
    if cite_note:
        notes.append(cite_note)
        refs = "; ".join(f"{c.chunk_id} ({c.title})" for c in chunks[:top_k])
        answer = f"{answer}\n\nSources: {refs}"

    return RAGResult(question=question, answer=answer, chunks=chunks, guardrail_notes=notes)


def faithfulness_score(
    question: str,
    answer: str,
    chunks: Sequence[RetrievedChunk],
    judge_model: str = DEFAULT_LLM,
) -> float:
    """
    RAGAS-style faithfulness via Ollama judge (0.0-1.0).
    Checks whether each claim in the answer is supported by retrieved context.
    """
    context = "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in chunks)
    prompt = (
        "You are evaluating faithfulness of an answer to retrieved context.\n"
        "Score 1.0 if every factual claim in the answer is fully supported by the context.\n"
        "Score 0.0 if any claim is unsupported or contradicts the context.\n"
        "Use values between 0 and 1 for partial support.\n"
        "Return ONLY a number.\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{context}\n\n"
        f"Answer:\n{answer}\n\n"
        "Faithfulness score:"
    )
    raw = ollama_chat(prompt, model=judge_model, temperature=0.0)
    m = re.search(r"0?\.\d+|1\.0|1|0", raw)
    if not m:
        return 0.0
    return float(max(0.0, min(1.0, float(m.group()))))


def build_improved_pipeline(
    chunk_records: List[Dict[str, Any]],
    client: Optional[QdrantClient] = None,
) -> Tuple[QdrantClient, SentenceTransformer, List[Dict[str, Any]]]:
    """
    Improvement: smaller chunks + overlap for finer retrieval granularity.
    """
    improved: List[Dict[str, Any]] = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=350,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    by_article: Dict[str, List[str]] = {}
    meta: Dict[str, Dict[str, str]] = {}
    for r in chunk_records:
        aid = r["article_id"]
        by_article.setdefault(aid, []).append(r["text"])
        meta[aid] = {"title": r["title"], "category_hint": r.get("category_hint", "")}

    for aid, parts in by_article.items():
        full = "\n".join(parts)
        for i, ch in enumerate(splitter.split_text(full)):
            if len(ch.strip()) < 80:
                continue
            improved.append(
                {
                    "chunk_id": f"{aid}_v2_c{i}",
                    "article_id": aid,
                    "title": meta[aid]["title"],
                    "text": ch.strip(),
                    "category_hint": meta[aid].get("category_hint", ""),
                }
            )
    # Reuse existing client; store improved chunks in a separate collection (no second file lock).
    qclient, model = build_vector_store(
        improved,
        client=client,
        collection_name=COLLECTION_NAME_V2,
    )
    return qclient, model, improved
