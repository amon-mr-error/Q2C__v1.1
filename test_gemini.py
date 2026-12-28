import unittest
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_openai import OpenAIEmbeddings

from graph_rag import RAGGraph


class GeminiTests(unittest.TestCase):
    @patch("graph_rag.get_api_key", return_value=None)
    def test_missing_key(self, _):
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
            RAGGraph([])

    @patch.object(OpenAIEmbeddings, "embed_documents", return_value=[[1., 0.]])
    @patch.object(OpenAIEmbeddings, "embed_query", return_value=[1., 0.])
    def test_graph(self, query, documents):
        graph = RAGGraph([{"text": "Policy", "meta": {"page": 0}}], api_key="dummy")
        self.assertEqual(graph.embedding_model.model, "gemini-embedding-2")
        graph.llm_fast = FakeListChatModel(responses=["policy"])
        graph.llm = FakeListChatModel(responses=["Answer"])
        result = graph.run("Which policy?")
        self.assertEqual(result["generation"], "Answer")
        query.assert_called_once_with("policy")
        documents.assert_called_once()
        query.side_effect = RuntimeError("Unavailable")
        with self.assertRaisesRegex(RuntimeError, "Unavailable"):
            graph.run("Which policy?")

    @patch("graph_rag.RAGGraph")
    @patch("gemini_config.get_api_key", return_value="dummy")
    def test_sample_chat(self, key, graph):
        from streamlit.testing.v1 import AppTest
        from langchain_core.documents import Document

        graph.return_value.run.return_value = {
            "generation": "30 days",
            "documents": [Document(page_content="Policy", metadata={"filename":"Sample", "page":0})],
        }
        app = AppTest.from_file("app.py").run()
        app.button[0].click().run()
        app.chat_input[0].set_value("When?").run()
        self.assertFalse(app.exception)
        self.assertIn("30 days", str(app.session_state["qa_history"]))
        app.sidebar.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.button[0].label, "Try sample travel policy")

    @patch("gemini_config.get_api_key", return_value="")
    def test_session_key(self, key):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file("app.py").run()
        app.sidebar.text_input[0].set_value("dummy").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.button[0].label, "Try sample travel policy")

    def test_google_transport(self):
        import json
        import httpx
        from gemini_config import BASE_URL, CHAT_MODEL, EMBED_MODEL

        calls = []

        def respond(client, request, **kwargs):
            body = json.loads(request.content)
            self.assertEqual(request.headers["Authorization"], "Bearer dummy")
            calls.append(body["model"])
            if body["model"] == EMBED_MODEL:
                self.assertEqual(str(request.url), BASE_URL + "embeddings")
                self.assertEqual(body["encoding_format"], "float")
                self.assertIsInstance(body["input"][0], str)
                data = [{"index": i, "object": "embedding", "embedding": [1., 0.]}
                        for i in range(len(body["input"]))]
                payload = {"data": data, "model": EMBED_MODEL, "object": "list"}
            else:
                self.assertEqual(str(request.url), BASE_URL + "chat/completions")
                payload = {"model": CHAT_MODEL, "object": "chat.completion",
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": "Hotel"}}]}
            return httpx.Response(200, request=request, json=payload)

        with patch.object(httpx.Client, "send", respond):
            graph = RAGGraph([{"text": "Hotel", "meta": {"page": 0}}], api_key="dummy")
            self.assertEqual(graph.run("What?")["generation"], "Hotel")
        self.assertEqual(calls, [EMBED_MODEL, CHAT_MODEL, EMBED_MODEL, CHAT_MODEL])

    @patch.dict("os.environ", {"GEMINI_API_KEY": "", "Gemini_API_Key": "dummy"})
    def test_mixed_case_secret(self):
        from gemini_config import get_api_key
        self.assertEqual(get_api_key(), "dummy")

    def test_answer_formatting(self):
        from assistant_ui import answer_html
        from langchain_core.documents import Document

        source = Document(page_content="Policy", metadata={"filename": "test.pdf", "page": 0})
        html = answer_html("* **Cover** (Source — test.pdf, Page 1)\n* <script>x</script> ![x](https://example.org)", [source])
        self.assertIn("<strong>Cover</strong>", html)
        self.assertIn('<span class="cite">p. 1</span>', html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
