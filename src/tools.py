from typing import List
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

try:
    from langchain_community.tools.tavily_search import TavilySearchResults
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False

from config import config


def _format_docs(docs: List[Document]) -> str:
    if not docs:
        return "No relevant documents found."

    out = []
    for i, doc in enumerate(docs, 1):
        source = (
            doc.metadata.get("source_file")
            or doc.metadata.get("source_url")
            or doc.metadata.get("source", "Unknown")
        )
        page = doc.metadata.get("page", "")
        page_str = f" (page {page + 1})" if page != "" else ""
        out.append(f"[Doc {i}] {source}{page_str}\n{doc.page_content.strip()}")

    return "\n\n---\n\n".join(out)


def create_retriever_tool(vsm):

    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the indexed knowledge base for relevant documents.
        Use this for questions that can be answered from uploaded files or previously indexed content.

        Args:
            query: search query string

        Returns:
            relevant document excerpts with source citations
        """
        results = vsm.search_with_scores(query, k=config.RETRIEVER_K)
        filtered = [(doc, score) for doc, score in results if score >= config.RETRIEVER_SCORE_THRESHOLD]

        if not filtered:
            return (
                "No relevant results found in the knowledge base. "
                "Try web search or upload relevant documents."
            )

        out = []
        for i, (doc, score) in enumerate(filtered, 1):
            source = (
                doc.metadata.get("source_file")
                or doc.metadata.get("source_url")
                or doc.metadata.get("source", "Unknown")
            )
            page = doc.metadata.get("page", "")
            page_str = f" (page {page + 1})" if page != "" else ""
            out.append(
                f"[Doc {i}] {source}{page_str} | score: {score:.2f}\n{doc.page_content.strip()}"
            )

        return "\n\n---\n\n".join(out)

    return search_knowledge_base


def create_web_search_tool():

    if not TAVILY_AVAILABLE or not config.TAVILY_API_KEY:

        @tool
        def web_search(query: str) -> str:
            """Search the web for current information not in the knowledge base.

            Args:
                query: search query

            Returns:
                web search results
            """
            return "Web search unavailable. Set TAVILY_API_KEY in your .env file."

        return web_search

    tavily = TavilySearchResults(
        max_results=config.WEB_SEARCH_MAX_RESULTS,
        tavily_api_key=config.TAVILY_API_KEY,
        include_answer=True,
    )

    @tool
    def web_search(query: str) -> str:
        """Search the web for real-time information not available in the knowledge base.
        Use for recent events, news, or facts not in uploaded documents.

        Args:
            query: search query

        Returns:
            formatted web results with URLs
        """
        try:
            results = tavily.invoke(query)
            if not results:
                return "No results found."
            out = []
            for i, r in enumerate(results, 1):
                out.append(
                    f"[Web {i}] {r.get('title', 'Untitled')}\n"
                    f"URL: {r.get('url', '')}\n"
                    f"{r.get('content', '')}"
                )
            return "\n\n---\n\n".join(out)
        except Exception as e:
            return f"Search error: {str(e)}"

    return web_search


def create_summarizer_tool():

    llm = ChatOpenAI(
        model=config.OPENAI_MODEL,
        temperature=0.0,
        openai_api_key=config.OPENAI_API_KEY,
    )

    @tool
    def summarize_text(text: str) -> str:
        """Summarize a long piece of text into concise bullet points.
        Use when documents are too long or user asks for a summary.

        Args:
            text: text to summarize

        Returns:
            bullet point summary
        """
        if len(text) < 200:
            return text

        prompt = PromptTemplate.from_template(
            "Summarize the following into clear bullet points. "
            "Keep key facts, figures, and conclusions.\n\n"
            "TEXT:\n{text}\n\nSUMMARY:"
        )
        chain = prompt | llm
        return chain.invoke({"text": text[:8000]}).content

    return summarize_text
