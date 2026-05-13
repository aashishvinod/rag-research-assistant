import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    OPENAI_TEMPERATURE = 0.0
    MAX_TOKENS = 2048

    EMBEDDING_MODEL = "text-embedding-3-small"

    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_documents")

    # retrieval
    RETRIEVER_K = 6
    RETRIEVER_SCORE_THRESHOLD = 0.3
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

    # tavily web search
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
    WEB_SEARCH_MAX_RESULTS = 5

    # agent loop
    AGENT_RECURSION_LIMIT = 25

    APP_TITLE = "RAG Research Assistant"


config = Config()
