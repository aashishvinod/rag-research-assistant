# RAG Research Assistant

A research assistant built on Retrieval-Augmented Generation (RAG) using LangChain, LangGraph, ChromaDB, and OpenAI. Uses a ReAct agent to dynamically decide whether to search indexed documents or the web before generating answers.

## Stack

- **LangChain** — document loading, text splitting, embeddings, tool definitions
- **LangGraph** — ReAct agent loop as a StateGraph
- **ChromaDB** — local vector store for document embeddings
- **OpenAI** — GPT-4o-mini for generation, text-embedding-3-small for embeddings
- **Tavily** — web search API
- **Streamlit** — UI

## How It Works

1. Documents (PDF, TXT, MD) are chunked and embedded into ChromaDB
2. User asks a question
3. The ReAct agent decides which tool to call: knowledge base search, web search, or summarizer
4. Retrieved context is passed to the LLM to generate a cited answer
5. An LLM-as-judge evaluator scores the answer on relevance, groundedness, and context utilization

## Project Structure

```
├── app.py                  # Streamlit frontend
├── requirements.txt
├── .env.example
└── src/
    ├── config.py           # settings
    ├── vector_store.py     # ChromaDB wrapper
    ├── tools.py            # LangChain tools
    ├── agent.py            # LangGraph ReAct agent
    └── evaluator.py        # answer quality scoring
```

## Setup

```bash
git clone https://github.com/yourusername/rag-research-assistant
cd rag-research-assistant

conda create -n rag-assistant python=3.11 -y
conda activate rag-assistant

pip install -r requirements.txt

cp .env.example .env
# add your API keys to .env

streamlit run app.py
```

## Environment Variables

```
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...   # optional, enables web search
```

## Deploy on Hugging Face Spaces

1. Create a new Space with Streamlit SDK
2. Upload all project files
3. Add `OPENAI_API_KEY` and `TAVILY_API_KEY` as Space secrets
