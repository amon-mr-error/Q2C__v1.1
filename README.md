# Query2Clause (Q2C)

> **Intelligent document analysis powered by Retrieval-Augmented Generation.**

🔗 **Live Demo:** [query2clausev1.streamlit.app](https://query2clausev1.streamlit.app/)

---

## What is Q2C?

Choose **Try the sample travel policy** or upload a text-based PDF. The assistant finds matching sentences with TF-IDF by default. Turn on **Generate answers with AI** for MiniLM retrieval and FLAN-T5 answers. Check the source passages for accuracy.

---

## How it Works

```
PDF Upload → Text Extraction & Chunking → FAISS → Local Answer + Retrieved Passages
```

1. **Ingest** — PDFs are parsed and split into overlapping text chunks.
2. **Index** — Chunks are embedded and stored in a FAISS vector store.
3. **Retrieve** — Search for passages similar to the question.
4. **Generate** — FLAN-T5 Small reads the question and up to 512 input tokens including the highest-ranked context.
5. **Verify** — Check the answer against the displayed pages.

---

## Key Features

| Feature | Detail |
|---|---|
| 📄 Multi-PDF Upload | Process multiple documents simultaneously |
| 🔍 Adaptive Query Rewriting | Available in the optional Mistral graph |
| 📚 Source Attribution | Inspect retrieved passages and page numbers |
| ⚙️ Tunable Retrieval | Adjust chunk size, overlap, top-K, and search mode (MMR / Similarity) |
| 🔐 Encrypted PDF Support | Password-protected PDFs handled natively |
| 📥 Export | Download the full knowledge base as JSON |

---

## Tech Stack

- **Frontend** — Streamlit + Custom CSS
- **RAG Pipeline** — LangGraph (4-node adaptive graph)
- **LLM** — Local FLAN-T5 Small by default
- **Embeddings** — `all-MiniLM-L6-v2` (sentence-transformers)
- **Vector Store** — FAISS (in-memory)

---

## Local Setup

```bash
git clone <repo-url>
cd pbl

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

The local app and graph require no API key. The first run downloads MiniLM and FLAN-T5 Small if missing. Once cached, set `HF_HUB_OFFLINE=1` to skip Hub checks.

Run `python evaluate.py` for a local answer/reference cosine similarity check or `python test.py` for the PDF benchmark. Local generation returns a complete answer in one chunk and skips query rewriting.

Optional hosted graph and RAGAS evaluation require Mistral access. To opt in, install `ragas` and `datasets` for the hosted evaluation and configure `.env` as follows.


```env
Q2C_BACKEND=mistral
MISTRAL_API_KEY_1=your_primary_key_here
MISTRAL_API_KEY_2=your_secondary_key_here
MISTRAL_MODEL=mistral-large-latest
```

The project also accepts a single key using `MISTRAL_API_KEY` if you only have one key.

Run the app:

```bash
streamlit run app.py
```

---

## Project Structure

```
pbl/
├── app.py              # Streamlit UI
├── graph_rag.py        # LangGraph RAG pipeline
├── ingest.py           # PDF parsing & chunking
├── evaluate.py         # RAGAS evaluation script
├── requirements.txt
└── .env                # API keys (not committed)
```
