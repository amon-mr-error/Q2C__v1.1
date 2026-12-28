# Query2Clause (Q2C)

> **Intelligent document analysis powered by Retrieval-Augmented Generation.**

🔗 **Live Demo:** [query2clausev1.streamlit.app](https://query2clausev1.streamlit.app/)

---

## What is Q2C?

Upload text-based PDFs or choose **Try sample travel policy**. Ask questions and inspect the retrieved passages and page numbers. Use Document tools to prepare encrypted PDFs, tune chunking or export text.

## Processing and privacy

Gemini is required. The Streamlit server extracts and splits PDF text. Gemini Embed receives the extracted chunks for indexing and embeds search queries. Gemini Flash-Lite rewrites questions. FAISS searches the session index on the server. The selected Gemini chat model receives the question and retrieved passages with filenames and page numbers to generate a cited answer. Verify citations against the original PDF.

Only use documents you can share with Gemini. Sample questions also use the API. Restrict deployment access to control usage and costs.

## Setup

Use Python 3.13 and create an environment in the project directory.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure environment variables or a private .env file. On Streamlit Cloud use root-level secrets.

```env
GEMINI_API_KEY=your_key_here
```

Create a key in [Google AI Studio](https://aistudio.google.com/apikey) for a Free Tier project without billing. Quotas apply. Set GEMINI_API_KEY once in the project .env for local use and in App settings → Secrets for Streamlit Cloud. All visitors share the configured project quota. Google may use free-tier content to improve products. Avoid confidential documents. Both models use Google's API through its OpenAI-compatible endpoint.

```bash
streamlit run app.py
python run_rag.py document.pdf "What is the cancellation policy?"
```

Run offline tests with `python -m unittest test_gemini`. The PDF benchmark (`python test.py`) and RAGAS evaluation (`python evaluate.py`, requires `ragas` and `datasets`) use the API.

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
