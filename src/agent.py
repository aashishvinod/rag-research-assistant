from typing import Annotated, TypedDict, Sequence, Literal
import operator

from langchain_core.messages import (
    BaseMessage, HumanMessage, SystemMessage, ToolMessage
)
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from config import config
from tools import create_retriever_tool, create_web_search_tool, create_summarizer_tool
from vector_store import VectorStoreManager


SYSTEM_PROMPT = """You are a research assistant that answers questions using retrieved context.

You have access to three tools:
- search_knowledge_base: search indexed documents and PDFs
- web_search: search the web for current information
- summarize_text: summarize long content

Guidelines:
- Always search the knowledge base first before going to the web
- Cite your sources in every answer using [Doc N] or [Web N] references
- If you cannot find relevant information, say so clearly
- Never fabricate citations or facts not present in retrieved context
- Keep answers concise and well structured"""


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]


class ToolNode:
    """Executes tool calls from the last AIMessage."""

    def __init__(self, tools: list):
        self.tools = {t.name: t for t in tools}

    def __call__(self, state: AgentState) -> AgentState:
        last = state["messages"][-1]
        results = []

        for call in getattr(last, "tool_calls", []):
            tool = self.tools.get(call["name"])
            if tool is None:
                output = f"Tool '{call['name']}' not found."
            else:
                try:
                    output = tool.invoke(call["args"])
                except Exception as e:
                    output = f"Error: {str(e)}"

            results.append(
                ToolMessage(
                    content=str(output),
                    tool_call_id=call["id"],
                    name=call["name"],
                )
            )

        return {"messages": results}


class RAGAgent:

    def __init__(self, vsm: VectorStoreManager):
        self.vsm = vsm
        self.tools = [
            create_retriever_tool(vsm),
            create_web_search_tool(),
            create_summarizer_tool(),
        ]
        self.llm = ChatOpenAI(
            model=config.OPENAI_MODEL,
            temperature=config.OPENAI_TEMPERATURE,
            max_tokens=config.MAX_TOKENS,
            openai_api_key=config.OPENAI_API_KEY,
        ).bind_tools(self.tools)
        self.graph = self._build_graph()

    def _call_model(self, state: AgentState) -> AgentState:
        messages = list(state["messages"])
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = self.llm.invoke(messages)
        return {"messages": [response]}

    def _should_continue(self, state: AgentState) -> Literal["tools", "__end__"]:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("agent", self._call_model)
        graph.add_node("tools", ToolNode(self.tools))
        graph.set_entry_point("agent")
        graph.add_conditional_edges("agent", self._should_continue, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
        return graph.compile()

    def invoke(self, message: str, history: list = None) -> dict:
        msgs = (history or []) + [HumanMessage(content=message)]
        result = self.graph.invoke(
            {"messages": msgs},
            config={"recursion_limit": config.AGENT_RECURSION_LIMIT},
        )

        final = result["messages"][-1]
        answer = getattr(final, "content", str(final))

        tool_calls = []
        for msg in result["messages"]:
            for tc in getattr(msg, "tool_calls", []):
                tool_calls.append({
                    "tool": tc["name"],
                    "input": tc["args"].get("query", tc["args"]),
                })

        return {"answer": answer, "messages": result["messages"], "tool_calls_made": tool_calls}

    def stream(self, message: str, history: list = None):
        msgs = (history or []) + [HumanMessage(content=message)]
        for step in self.graph.stream(
            {"messages": msgs},
            config={"recursion_limit": config.AGENT_RECURSION_LIMIT},
            stream_mode="updates",
        ):
            yield step
