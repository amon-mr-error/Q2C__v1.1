"""Public Q2C assistant. Documents and indexes live in the visitor's session."""
import re
import streamlit as st
from ingest import ingest_pdf

SAMPLE = [
    "Travel policy. Employees must request travel approval from their manager at least seven days before departure. Economy class is required for domestic flights. Hotel bookings are limited to ₹6,000 per night.",
    "Expense claims. Employees must submit expense claims within 30 days of returning from a trip. Receipts are required for expenses above ₹500. Approved claims are reimbursed within ten working days.",
]
QUESTIONS = ["When must employees submit expense claims?", "What is the hotel limit?", "When should I request travel approval?"]


def quotes(chunks, question):
    from sklearn.feature_extraction.text import TfidfVectorizer

    rows = [(sentence, c["meta"]) for c in chunks
            for sentence in re.split(r"(?<=[.!?])\s+", c["text"]) if sentence.strip()]
    if not rows:
        return []
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        corpus = matrix.fit_transform([s for s, _ in rows])
    except ValueError:
        return []
    scores = (corpus @ matrix.transform([question]).T).toarray().ravel()
    return [rows[i] for i in scores.argsort()[::-1][:3] if scores[i] > 0]


def answer(question, use_ai):
    state = st.session_state
    if use_ai:
        try:
            with st.spinner("Running MiniLM and FLAN-T5 on the server. First use may take a minute…"):
                if "qa_graph" not in state:
                    from graph_rag import RAGGraph
                    state.qa_graph = RAGGraph(state.qa_docs, k=3)
                result = state.qa_graph.run(question)
                sources = [(d.page_content, d.metadata) for d in result["documents"]]
                if result["generation"] and sources:
                    return "FLAN-T5", result["generation"], sources
        except Exception:
            st.warning("The model could not load or answer. Showing matching text instead.")
    hits = quotes(state.qa_docs, question)
    return "Closest passage", hits[0][0] if hits else "No matching text found. Try terms from the document.", hits


def display(question, mode, response, sources):
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        st.caption(mode)
        st.text(response)
        if sources:
            meta = sources[0][1]
            st.caption(f"{meta['filename']}  ·  Page {meta['page'] + 1}")
            with st.expander("View source passages"):
                for text, meta in sources:
                    st.caption(f"{meta['filename']}  ·  Page {meta['page'] + 1}")
                    st.text(text)


def render():
    state = st.session_state
    st.title("Query2Clause")
    st.write("Ask questions about a PDF and check the answer against the original page.")
    use_ai = st.sidebar.toggle("Generate answers with AI", value=False)
    st.sidebar.caption("MiniLM retrieves passages and FLAN-T5 Small writes a short answer. Leave off for instant text matches.")
    if "qa_docs" not in state:
        if st.button("Try the sample travel policy", type="primary"):
            state.qa_docs = [dict(text=text, meta=dict(filename="Sample travel policy", page=i))
                             for i, text in enumerate(SAMPLE)]
            state.qa_sample = True
            st.rerun()
        st.divider()
        files = st.file_uploader("Or upload your PDFs", type="pdf", accept_multiple_files=True)
        st.caption("Use text-based PDFs without confidential information. Files are processed on the app server.")
        if files and st.button("Open documents", type="primary"):
            try:
                chunks = []
                for file in files:
                    for chunk in ingest_pdf(file.getvalue()):
                        chunk["meta"]["filename"] = file.name
                        chunks.append(chunk)
            except Exception:
                st.error("Could not read a PDF. Try an unlocked, text-based document.")
                return
            if not chunks:
                st.warning("No text found. Scanned pages need OCR first.")
                return
            state.qa_docs = chunks
            state.qa_sample = False
            st.rerun()
        return

    if st.sidebar.button("Change documents"):
        for key in ("qa_docs", "qa_graph", "qa_history", "qa_sample"):
            state.pop(key, None)
        st.rerun()
    if st.sidebar.button("Clear chat"):
        state.qa_history = []
    names = sorted({c["meta"]["filename"] for c in state.qa_docs})
    st.caption("  ·  ".join(names))
    with st.expander("Read document text"):
        for c in state.qa_docs[:100]:
            st.caption(f"{c['meta']['filename']}  ·  Page {c['meta']['page'] + 1}")
            st.text(c["text"])
        if len(state.qa_docs) > 100:
            st.caption("Preview limited to the first 100 chunks.")
    suggestion = None
    if state.qa_sample:
        for q in QUESTIONS:
            if st.button(q):
                suggestion = q
    history = state.setdefault("qa_history", [])
    for row in history:
        display(*row)
    prompt = st.chat_input("Ask about these documents", max_chars=500) or suggestion
    if prompt and prompt.strip():
        row = (prompt, *answer(prompt, use_ai))
        history.append(row)
        display(*row)
