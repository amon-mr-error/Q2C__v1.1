import unittest
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_mistralai import MistralAIEmbeddings

from graph_rag import RAGGraph


class MistralTests(unittest.TestCase):
    @patch("graph_rag.get_mistral_api_key", return_value=None)
    def test_missing_key(self, _):
        with self.assertRaisesRegex(ValueError, "MISTRAL_API_KEY"):
            RAGGraph([])

    @patch.object(MistralAIEmbeddings, "embed_documents", return_value=[[1., 0.]])
    @patch.object(MistralAIEmbeddings, "embed_query", return_value=[1., 0.])
    @patch("graph_rag.answer_model", return_value="mistral-small-latest")
    def test_graph(self, model, query, documents):
        graph = RAGGraph([{"text": "Policy", "meta": {"page": 0}}], api_key="dummy")
        self.assertEqual(graph.embedding_model.model, "mistral-embed")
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
    @patch("mistral_keys.get_mistral_api_key", return_value="dummy")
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
        self.assertIn("30 days", [item.value for item in app.text])
        app.sidebar.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.button[0].label, "Try sample travel policy")

    @patch.dict("os.environ", MISTRAL_MODEL="mistral-large-2411")
    @patch("httpx.get")
    def test_legacy_model(self, get):
        from mistral_keys import answer_model, LARGE_MODEL, SMALL_MODEL

        for available in (SMALL_MODEL, LARGE_MODEL):
            get.return_value.json.return_value = {"data": [{"id": available}]}
            self.assertEqual(answer_model("dummy"), available)

    def test_billing_error(self):
        import httpx
        from assistant_ui import request_error

        response = httpx.Response(402, request=httpx.Request("POST", "https://example.org"))
        wrapped = RuntimeError("retry failed")
        wrapped.__cause__ = httpx.HTTPStatusError("private", request=response.request, response=response)
        for error in (wrapped, ValueError("Error response 402 private")):
            self.assertIn("402", request_error(error))
            self.assertNotIn("private", request_error(error))
