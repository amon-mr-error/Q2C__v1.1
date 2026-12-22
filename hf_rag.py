"""Small, lazy Hugging Face RAG helper for local use.

This module provides a safe, optional dependency wrapper so the main app
can import it even if heavy ML libraries are missing. It exposes three
primary helpers:

- build_faiss_index(chunks, embed_model_name) -> (index, texts, metadatas, embed_dim)
- retrieve(index, texts, metadatas, query, embedder, k=4) -> list of (text, meta, score)
- generate_answer(model_name, prompt, device=-1, max_length=256) -> str

Notes:
- This uses sentence-transformers for embeddings and faiss-cpu for vector
  search. Both are optional; the module raises informative ImportError
  if used without installing them.
- The functions prefer lazily-instantiated models so import-time is cheap.
"""
from functools import lru_cache
from typing import List, Tuple, Dict, Any, Optional


def _ensure_embeddings():
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise ImportError(
            "sentence-transformers is required for embeddings. Install with: pip install sentence-transformers"
        ) from e
    return SentenceTransformer


def _ensure_faiss():
    try:
        import faiss
    except Exception as e:
        raise ImportError(
            "faiss-cpu is required for local vector search. Install with: pip install faiss-cpu"
        ) from e
    return faiss


@lru_cache(maxsize=1)
def _local_generator(model_name, device):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.to("cpu" if device < 0 else f"cuda:{device}")
    return tokenizer, model.eval()


def qa_prompt(question, passages):
    # Keep the question and highest-ranked passages when truncating.
    return f"question: {question} context: " + "\n".join(passages)


def build_faiss_index(
    chunks: List[Dict[str, Any]],
    embed_model_name: str = "sentence-transformers/all-mpnet-base-v2",
    normalize: bool = True,
) -> Tuple[Any, List[str], List[Dict[str, Any]], int]:
    """Build a FAISS index from chunk dicts returned by `ingest_pdf()`.

    Returns: (index, texts, metadatas, embed_dim)
    """
    SentenceTransformer = _ensure_embeddings()
    faiss = _ensure_faiss()

    texts = [c["text"] for c in chunks]
    metadatas = [c.get("meta", {}) for c in chunks]

    if len(texts) == 0:
        raise ValueError("No chunks provided to build index")

    embedder = SentenceTransformer(embed_model_name)
    embs = embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    if normalize:
        faiss.normalize_L2(embs)

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim) if normalize else faiss.IndexFlatL2(dim)
    index.add(embs)

    return index, texts, metadatas, dim


def retrieve(
    index: Any,
    texts: List[str],
    metadatas: List[Dict[str, Any]],
    query: str,
    embedder: Optional[Any] = None,
    embed_model_name: str = "sentence-transformers/all-mpnet-base-v2",
    k: int = 4,
) -> List[Tuple[str, Dict[str, Any], float]]:
    """Retrieve top-k passages for a query. Returns list of (text, meta, score).

    You can pass a pre-instantiated embedder (SentenceTransformer) to avoid
    reconstructing it.
    """
    SentenceTransformer = _ensure_embeddings()
    faiss = _ensure_faiss()

    if embedder is None:
        embedder = SentenceTransformer(embed_model_name)

    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    results: List[Tuple[str, Dict[str, Any], float]] = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        if idx < 0 or idx >= len(texts):
            continue
        results.append((texts[idx], metadatas[idx], float(score)))
    return results


def generate_answer(
    model_name: str,
    prompt: str,
    device: int = -1,
    max_length: int = 256,
    do_sample: bool = False,
) -> str:
    """Run a local sequence-to-sequence model without a hosted API."""
    tokenizer, model = _local_generator(model_name, device)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    output = model.generate(**inputs.to(model.device), max_new_tokens=max_length,
                            do_sample=do_sample)
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


# Small smoke test when executed directly
if __name__ == "__main__":
    print("hf_rag.py smoke test: building index with dummy chunk data (this will fail if optional deps not installed)")
    dummy = [
        {"text": "Policy A says the insured must notify within 30 days.", "meta": {"page": 0, "chunk_index": 0}},
        {"text": "Contract B requires arbitration for disputes.", "meta": {"page": 1, "chunk_index": 0}},
    ]
    try:
        idx, texts, metas, dim = build_faiss_index(dummy)
        print("Index built. dim=", dim)
        # retrieve
        embs = _ensure_embeddings()("sentence-transformers/all-mpnet-base-v2")
        res = retrieve(idx, texts, metas, "When must the insured notify?", embedder=embs)
        print("Retrieve result:", res)
    except Exception as e:
        print("Optional dependency missing or error during smoke test:", e)
