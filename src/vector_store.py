import os
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    WebBaseLoader,
)

from config import config


class VectorStoreManager:

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            openai_api_key=config.OPENAI_API_KEY,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        )
        self._store = None
        self._init_store()

    def _init_store(self):
        os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
        self._store = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )

    @property
    def store(self):
        if self._store is None:
            self._init_store()
        return self._store

    def _hash(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _load_file(self, path: str) -> List[Document]:
        ext = Path(path).suffix.lower()
        loaders = {
            ".pdf": PyPDFLoader,
            ".txt": TextLoader,
            ".md": UnstructuredMarkdownLoader,
        }
        if ext not in loaders:
            raise ValueError(f"Unsupported file type: {ext}")
        return loaders[ext](path).load()

    def add_files(self, file_paths: List[str]) -> Dict[str, Any]:
        results = {"success": [], "failed": [], "total_chunks": 0}

        for fp in file_paths:
            try:
                docs = self._load_file(fp)
                chunks = self.splitter.split_documents(docs)
                for chunk in chunks:
                    chunk.metadata["source_file"] = Path(fp).name
                    chunk.metadata["doc_hash"] = self._hash(chunk.page_content)
                self.store.add_documents(chunks)
                results["success"].append(fp)
                results["total_chunks"] += len(chunks)
            except Exception as e:
                results["failed"].append({"file": fp, "error": str(e)})

        return results

    def add_urls(self, urls: List[str]) -> Dict[str, Any]:
        results = {"success": [], "failed": [], "total_chunks": 0}

        for url in urls:
            try:
                docs = WebBaseLoader(url).load()
                chunks = self.splitter.split_documents(docs)
                for chunk in chunks:
                    chunk.metadata["source_url"] = url
                    chunk.metadata["doc_hash"] = self._hash(chunk.page_content)
                self.store.add_documents(chunks)
                results["success"].append(url)
                results["total_chunks"] += len(chunks)
            except Exception as e:
                results["failed"].append({"url": url, "error": str(e)})

        return results

    def add_text(self, text: str, metadata: Optional[Dict] = None) -> Dict:
        doc = Document(page_content=text, metadata=metadata or {})
        chunks = self.splitter.split_documents([doc])
        for chunk in chunks:
            chunk.metadata["doc_hash"] = self._hash(chunk.page_content)
        self.store.add_documents(chunks)
        return {"total_chunks": len(chunks)}

    def search(self, query: str, k: int = None) -> List[Document]:
        return self.store.similarity_search(query, k=k or config.RETRIEVER_K)

    def search_with_scores(self, query: str, k: int = None):
        return self.store.similarity_search_with_relevance_scores(
            query, k=k or config.RETRIEVER_K
        )

    def as_retriever(self):
        return self.store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": config.RETRIEVER_K,
                "score_threshold": config.RETRIEVER_SCORE_THRESHOLD,
            },
        )

    def stats(self) -> Dict:
        return {
            "total_documents": self.store._collection.count(),
            "collection": config.CHROMA_COLLECTION_NAME,
        }

    def clear(self):
        self.store._collection.delete(where={"doc_hash": {"$ne": ""}})
