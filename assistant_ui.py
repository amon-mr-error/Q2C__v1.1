"""Public Q2C assistant. Documents and indexes live in the visitor's session."""
from mistral_keys import fast_model
from base64 import b64encode
import streamlit as st
from ingest import ingest_pdf

SAMPLE = [
    "Travel policy. Employees must request travel approval from their manager at least seven days before departure. Economy class is required for domestic flights. Hotel bookings are limited to ₹6,000 per night.",
    "Expense claims. Employees must submit expense claims within 30 days of returning from a trip. Receipts are required for expenses above ₹500. Approved claims are reimbursed within ten working days.",
]
QUESTIONS = ["When must employees submit expense claims?", "What is the hotel limit?", "When should I request travel approval?"]


def open_documents(chunks, sample):
    state = st.session_state
    state.qa_docs = chunks
    state.qa_sample = sample
    state.qa_history = []
    state.pop("qa_graph", None)
    state.workspace = "PDF assistant"


def reset():
    for key in ("qa_docs", "qa_sample", "qa_graph", "qa_history", "uploads"):
        st.session_state.pop(key, None)


def workflow(stage):
    nodes = [
        ("PDF input", "M6 2h8l5 5v15H5V2z M14 2v6h5 M9 12h6 M9 16h4"),
        ("Embed text", "M12 2 2 7l10 5 10-5z M2 12l10 5 10-5 M2 17l10 5 10-5"),
        ("Find clauses", "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6"),
        ("Answer", "M3 4h18v13H9l-6 5z M8 9h8 M8 13h5"),
    ]
    parts = []
    for i, (name, path) in enumerate(nodes):
        status = "done" if i < stage else "current" if i == stage else ""
        color = ["#ff8973", "#bf9bff", "#76c2ff", "#62dbb0"][i]
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
               f'stroke="{color}" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round">'
               f'<path d="{path}"/></svg>')
        icon = b64encode(svg.encode()).decode()
        parts.append(f'<div class="step {status}"><div class="node">'
                     f'<img alt="" width="32" src="data:image/svg+xml;base64,{icon}"></div>{name}</div>')
    label = ["Waiting for PDFs", "Index pending", "Ready for questions", "Generating", "Answer ready"][stage]
    st.html(f'<div class="canvas"><div class="bar">Document workflow <span>{label}</span></div>'
            f'<div class="flow">{"".join(parts)}</div></div>')


def display(question, response, sources):
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant", avatar=":material/account_tree:"):
        st.text(response)
        if sources:
            with st.expander(f"Source passages · {len(sources)}"):
                for doc in sources:
                    st.text(f"{doc.metadata['filename']}  ·  Page {doc.metadata['page'] + 1}")
                    st.text(doc.page_content)


def request_error(exc):
    # Embedding failures are wrapped by Tenacity. Chat errors include the HTTP
    # status in the exception text. Never show the raw provider response.
    while exc is not None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        for code, message in {
            402: "Mistral rejected the request (402). Check the API budget and plan for this key in Mistral Studio.",
            401: "Mistral rejected the API key (401). Check the server secrets.",
            403: "Mistral denied access (403). Check model permissions.",
            429: "Mistral rate limit reached (429). Wait before retrying.",
        }.items():
            if status == code or f"Error response {code} " in str(exc):
                return message
        exc = exc.__cause__ or exc.__context__
    return "Request failed. Check the server configuration and Mistral availability."


def render():
    state = st.session_state
    st.sidebar.divider()
    st.sidebar.caption("MODEL SETTINGS")
    for label, model in [("Embeddings", "mistral-embed"),
                         ("Query rewriting", fast_model()),
                         ("Answers", state.qa_graph.answer_model if "qa_graph" in state else "Auto · Large 4 or Small")]:
        st.sidebar.markdown(f"**{label}**  \n`{model}`")
    st.title("PDF assistant")
    canvas = st.empty()
    if "qa_docs" not in state:
        with canvas.container():
            workflow(0)
        st.subheader("Add documents")
        st.caption("Mistral receives extracted text, questions and source passages. Only upload PDFs you can share.")
        files = st.file_uploader("Upload text-based PDFs", type="pdf", accept_multiple_files=True,
                                 key="uploads", label_visibility="collapsed")
        if files:
            if st.button("Index with Mistral", type="primary", icon=":material/play_arrow:"):
                chunks = []
                try:
                    for file in files:
                        pages = ingest_pdf(file.getvalue())
                        if not pages:
                            st.warning("A PDF has no readable text. Run OCR first.")
                            return
                        for chunk in pages:
                            chunk["meta"]["filename"] = file.name
                        chunks.extend(pages)
                except Exception:
                    st.error("Could not read a PDF. Open encrypted files in Document tools.")
                    return
                state.qa_docs = chunks
                state.qa_sample = False
                state.qa_history = []
                st.rerun()
        else:
            sample = [dict(text=t, meta=dict(filename="Sample travel policy", page=i))
                      for i, t in enumerate(SAMPLE)]
            st.button("Try sample travel policy", type="primary", icon=":material/play_arrow:",
                      on_click=open_documents, args=(sample, True))

        return

    st.sidebar.divider()
    st.sidebar.button("Change documents", on_click=reset, icon=":material/swap_horiz:")
    if st.sidebar.button("Clear chat", icon=":material/delete_outline:"):
        state.qa_history = []
    if "qa_graph" not in state:
        with canvas.container():
            workflow(1)
        try:
            with st.spinner("Indexing document text with Mistral…"):
                from graph_rag import RAGGraph
                state.qa_graph = RAGGraph(state.qa_docs, k=3)
                st.rerun()
        except Exception as exc:
            st.error(request_error(exc))
            if st.button("Retry indexing"):
                st.rerun()
            return

    history = state.qa_history
    with canvas.container():
        workflow(4 if history else 2)
    names = sorted({c["meta"]["filename"] for c in state.qa_docs})
    with st.expander(f"Document preview · {len(names)}"):
        for c in state.qa_docs[:100]:
            st.text(f"{c['meta']['filename']}  ·  Page {c['meta']['page'] + 1}")
            st.text(c["text"])
        if len(state.qa_docs) > 100:
            st.caption("Preview limited to the first 100 chunks.")
    st.subheader("Chat")
    suggestion = None
    if state.qa_sample and not history:
        for q in QUESTIONS:
            if st.button(q, icon=":material/arrow_outward:"):
                suggestion = q
    for row in history:
        display(*row)
    prompt = st.chat_input("Ask about your documents", max_chars=500) or suggestion
    if prompt and prompt.strip():
        with canvas.container():
            workflow(3)
        try:
            with st.spinner("Finding clauses and generating an answer with Mistral…"):
                result = state.qa_graph.run(prompt)
        except Exception as exc:
            with canvas.container():
                workflow(2)
            st.error(request_error(exc))
            st.text(prompt)
            return
        history.append((prompt, result["generation"], result["documents"]))
        st.rerun()
