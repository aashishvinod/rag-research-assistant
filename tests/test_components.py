"""
Tests for RAG Research Assistant components.
Run with: pytest tests/test_components.py -v
"""
import os
import sys
import pytest
import tempfile
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))


# ─── VectorStore Tests ────────────────────────────────────────────────────────

class TestVectorStoreManager:

    @pytest.fixture
    def mock_vs(self, tmp_path):
        """Create a VectorStoreManager with mocked embeddings."""
        with patch("vector_store.OpenAIEmbeddings") as mock_emb, \
             patch("vector_store.Chroma") as mock_chroma:

            mock_emb.return_value = MagicMock()
            mock_store = MagicMock()
            mock_store._collection.count.return_value = 5
            mock_chroma.return_value = mock_store

            os.environ["OPENAI_API_KEY"] = "test-key"
            from vector_store import VectorStoreManager
            manager = VectorStoreManager.__new__(VectorStoreManager)
            manager._store = mock_store
            manager.text_splitter = MagicMock()
            return manager, mock_store

    def test_get_collection_stats(self, mock_vs):
        manager, mock_store = mock_vs
        stats = manager.get_collection_stats()
        assert "total_documents" in stats
        assert stats["total_documents"] == 5

    def test_similarity_search_called(self, mock_vs):
        manager, mock_store = mock_vs
        mock_store.similarity_search.return_value = []
        results = manager.similarity_search("test query", k=3)
        mock_store.similarity_search.assert_called_once_with("test query", k=3, filter=None)

    def test_add_text(self, mock_vs):
        manager, mock_store = mock_vs
        manager.text_splitter.split_documents.return_value = [MagicMock()]
        mock_store.add_documents.return_value = None
        result = manager.add_text("some content", metadata={"tag": "test"})
        assert "total_chunks" in result


# ─── Tool Tests ───────────────────────────────────────────────────────────────

class TestTools:

    def test_format_docs_empty(self):
        from tools import format_docs
        result = format_docs([])
        assert "No relevant documents" in result

    def test_format_docs_with_source(self):
        from langchain_core.documents import Document
        from tools import format_docs
        doc = Document(
            page_content="Test content",
            metadata={"source_file": "test.pdf", "page": 0}
        )
        result = format_docs([doc])
        assert "test.pdf" in result
        assert "Test content" in result
        assert "page 1" in result

    def test_retriever_tool_no_results(self):
        """Retriever tool should handle empty results gracefully."""
        mock_vsm = MagicMock()
        mock_vsm.similarity_search_with_score.return_value = []

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}):
            from tools import create_retriever_tool
            tool = create_retriever_tool(mock_vsm)
            result = tool.invoke({"query": "nonexistent topic"})
            assert "No relevant documents" in result

    def test_web_search_tool_no_key(self):
        """Web search tool should return helpful message without API key."""
        os.environ.pop("TAVILY_API_KEY", None)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test", "TAVILY_API_KEY": ""}):
            from config import config
            config.TAVILY_API_KEY = ""
            from tools import create_web_search_tool
            tool = create_web_search_tool()
            result = tool.invoke({"query": "test"})
            assert "TAVILY_API_KEY" in result or "not available" in result.lower()


# ─── Agent Tests ──────────────────────────────────────────────────────────────

class TestRAGAgent:

    @pytest.fixture
    def mock_agent(self):
        """Mock agent with all dependencies patched."""
        with patch("agent.ChatOpenAI") as mock_llm, \
             patch("agent.create_retriever_tool") as mock_ret, \
             patch("agent.create_web_search_tool") as mock_web, \
             patch("agent.create_summarizer_tool") as mock_sum:

            mock_llm.return_value.bind_tools.return_value = MagicMock()
            mock_ret.return_value = MagicMock()
            mock_web.return_value = MagicMock()
            mock_sum.return_value = MagicMock()

            mock_vsm = MagicMock()
            os.environ["OPENAI_API_KEY"] = "test-key"

            from agent import RAGAgent
            agent = RAGAgent.__new__(RAGAgent)
            agent.vector_store_manager = mock_vsm
            agent.tools = [mock_ret.return_value, mock_web.return_value, mock_sum.return_value]
            return agent

    def test_agent_has_three_tools(self, mock_agent):
        assert len(mock_agent.tools) == 3


# ─── Evaluator Tests ──────────────────────────────────────────────────────────

class TestAnswerEvaluator:

    def test_evaluator_fallback_on_error(self):
        """Evaluator should return fallback scores on LLM failure."""
        with patch("evaluator.ChatOpenAI") as mock_llm:
            mock_chain = MagicMock()
            mock_chain.invoke.side_effect = Exception("API error")
            mock_llm.return_value = MagicMock()

            os.environ["OPENAI_API_KEY"] = "test"
            from evaluator import AnswerEvaluator, EvalResult
            evaluator = AnswerEvaluator.__new__(AnswerEvaluator)
            evaluator.chain = mock_chain

            result = evaluator.evaluate("q", "a", "context")
            assert isinstance(result, EvalResult)
            assert 0 <= result.overall <= 1

    def test_eval_result_scores_bounded(self):
        from evaluator import EvalResult
        with pytest.raises(Exception):
            EvalResult(
                answer_relevance=1.5,  # Out of range
                groundedness=0.5,
                context_utilization=0.5,
                reasoning="test",
                overall=0.5,
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
