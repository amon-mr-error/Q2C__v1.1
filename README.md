# Query2Clause (Q2C)

> **Intelligent document analysis powered by Retrieval-Augmented Generation.**

🔗 **Live Demo:** [query2clausev1.streamlit.app](https://query2clausev1.streamlit.app/)

---

## What is Q2C?

Upload text-based PDFs or choose **Try sample travel policy**. Ask questions and inspect the retrieved passages and page numbers. Use Document tools to prepare encrypted PDFs, tune chunking or export text.

## Processing and privacy

Mistral is required. The Streamlit server extracts and splits PDF text. Mistral Embed receives the extracted chunks for indexing and embeds search queries. Mistral Small rewrites questions. FAISS searches the session index on the server. The selected Mistral chat model receives the question and retrieved passages with filenames and page numbers to generate a cited answer. Verify citations against the original PDF.

Only use documents you can share with Mistral. Sample questions also use the API. Restrict deployment access to control usage and costs.

## Setup

Use Python 3.13 and create an environment in the project directory.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure environment variables or a private .env file. On Streamlit Cloud use root-level secrets.

```env
MISTRAL_API_KEY=your_key_here
MISTRAL_FAST_MODEL=mistral-small-latest
MISTRAL_MODEL=mistral-large-4-0
```

The app checks the API model catalog when indexing. Large 4 is preferred for answers. If unavailable or the lookup fails, it uses Mistral Small. This also applies to the old mistral-large-2411 and mistral-large-latest settings. Set MISTRAL_MODEL=mistral-small-latest to always use Small. Model availability does not guarantee free usage.

The first nonempty key wins, starting with MISTRAL_API_KEY and then MISTRAL_API_KEY_1 through MISTRAL_API_KEY_10. API errors do not rotate keys or switch to a local model.

```bash
streamlit run app.py
python run_rag.py document.pdf "What is the cancellation policy?"
```

Run offline tests with `python -m unittest test_mistral`. The PDF benchmark (`python test.py`) and RAGAS evaluation (`python evaluate.py`, requires `ragas` and `datasets`) use the API.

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
