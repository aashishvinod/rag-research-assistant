import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from config import config
from vector_store import VectorStoreManager
from agent import RAGAgent
from evaluator import AnswerEvaluator


st.set_page_config(
    page_title="RAG Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg: #0d1117;
    --surface: #161b22;
    --surface2: #1c2128;
    --border: #30363d;
    --accent: #58a6ff;
    --accent2: #bc8cff;
    --text: #c9d1d9;
    --muted: #8b949e;
    --green: #3fb950;
    --yellow: #d29922;
    --red: #f85149;
}

.stApp { background: var(--bg); font-family: 'Inter', sans-serif; color: var(--text); }

[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] * { color: var(--text) !important; }

.stTextInput input, .stTextArea textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 6px !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextInput input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 2px rgba(88,166,255,0.15) !important; }

.stButton button {
    background: var(--accent) !important;
    color: #0d1117 !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
}
.stButton button:hover { opacity: 0.85 !important; }

.msg {
    padding: 14px 18px;
    border-radius: 8px;
    margin: 6px 0;
    font-size: 14px;
    line-height: 1.6;
}
.msg.user {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    margin-left: 60px;
}
.msg.assistant {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent2);
    margin-right: 60px;
}
.msg .label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}
.msg.user .label { color: var(--accent); }
.msg.assistant .label { color: var(--accent2); }

.tool-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    margin: 2px 2px 0 0;
}
.tool-tag.kb { background: rgba(88,166,255,0.1); color: var(--accent); border: 1px solid var(--accent); }
.tool-tag.web { background: rgba(63,185,80,0.1); color: var(--green); border: 1px solid var(--green); }
.tool-tag.sum { background: rgba(188,140,255,0.1); color: var(--accent2); border: 1px solid var(--accent2); }

.stat-box {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 16px;
    text-align: center;
}
.stat-box .val { font-size: 22px; font-weight: 700; font-family: 'JetBrains Mono', monospace; color: var(--accent); }
.stat-box .lbl { font-size: 11px; color: var(--muted); margin-top: 2px; text-transform: uppercase; letter-spacing: 0.06em; }

.score-row { margin: 5px 0; }
.score-label { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 3px; }
.score-track { background: var(--border); border-radius: 3px; height: 5px; overflow: hidden; }
.score-fill { height: 100%; border-radius: 3px; }

hr { border-color: var(--border) !important; }

[data-testid="stFileUploaderDropzone"] {
    background: var(--surface2) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 6px !important;
}
</style>
""", unsafe_allow_html=True)


# session state
def init():
    defaults = {
        "messages": [],
        "agent": None,
        "vsm": None,
        "evaluator": None,
        "ready": False,
        "show_scores": True,
        "score_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init()


def setup(api_key: str, tavily_key: str = "") -> bool:
    try:
        os.environ["OPENAI_API_KEY"] = api_key
        if tavily_key:
            os.environ["TAVILY_API_KEY"] = tavily_key
        config.OPENAI_API_KEY = api_key
        config.TAVILY_API_KEY = tavily_key

        with st.spinner("Loading vector store..."):
            st.session_state.vsm = VectorStoreManager()
        with st.spinner("Building agent..."):
            st.session_state.agent = RAGAgent(st.session_state.vsm)
        with st.spinner("Setting up evaluator..."):
            st.session_state.evaluator = AnswerEvaluator()

        st.session_state.ready = True
        return True
    except Exception as e:
        st.error(f"Setup failed: {e}")
        return False


# sidebar
with st.sidebar:
    st.markdown("""
    <div style="padding: 6px 0 14px;">
        <div style="font-family: 'JetBrains Mono', monospace; font-size: 14px; font-weight: 600; color: #c9d1d9;">RAG Research Assistant</div>
        <div style="font-size: 11px; color: #8b949e; margin-top: 3px;">LangChain · LangGraph · ChromaDB</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("**Configuration**")

    oai_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    tav_key = st.text_input("Tavily API Key (optional)", type="password", value=os.getenv("TAVILY_API_KEY", ""))
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"])
    config.OPENAI_MODEL = model

    if st.button("Initialize Agent", use_container_width=True):
        if not oai_key:
            st.error("OpenAI API key is required.")
        else:
            if setup(oai_key, tav_key):
                st.success("Agent ready")

    status = "🟢 Ready" if st.session_state.ready else "🔴 Not initialized"
    st.caption(status)

    st.divider()
    st.markdown("**Knowledge Base**")

    uploads = st.file_uploader("Upload files", type=["pdf", "txt", "md"], accept_multiple_files=True)

    if uploads and st.session_state.ready:
        if st.button("Index Documents", use_container_width=True):
            tmp_paths = []
            try:
                with st.spinner("Indexing..."):
                    for f in uploads:
                        suffix = Path(f.name).suffix
                        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                        tmp.write(f.read())
                        tmp.close()
                        tmp_paths.append(tmp.name)

                    res = st.session_state.vsm.add_files(tmp_paths)
                    st.success(f"Indexed {len(res['success'])} file(s) → {res['total_chunks']} chunks")
                    if res["failed"]:
                        st.warning(f"{len(res['failed'])} file(s) failed")
            finally:
                for p in tmp_paths:
                    try:
                        os.unlink(p)
                    except Exception:
                        pass

    url = st.text_input("Index URL", placeholder="https://example.com/article")
    if url and st.session_state.ready:
        if st.button("Add URL", use_container_width=True):
            with st.spinner("Scraping..."):
                res = st.session_state.vsm.add_urls([url])
                if res["success"]:
                    st.success(f"{res['total_chunks']} chunks added")
                else:
                    st.error("Failed to index URL")

    if st.session_state.ready:
        stats = st.session_state.vsm.stats()
        st.markdown(
            f'<div class="stat-box" style="margin-top:10px;">'
            f'<div class="val">{stats["total_documents"]}</div>'
            f'<div class="lbl">Indexed Chunks</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if st.session_state.ready:
        if st.button("Clear Knowledge Base", use_container_width=True):
            st.session_state.vsm.clear()
            st.info("Knowledge base cleared.")

    st.divider()
    st.session_state.show_scores = st.toggle("Show quality scores", value=True)

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.score_history = []
        st.rerun()


# main area
st.markdown("""
<div style="padding: 10px 0 16px; border-bottom: 1px solid #30363d; margin-bottom: 20px;">
    <div style="font-family: 'JetBrains Mono', monospace; font-size: 18px; font-weight: 600;">🔬 RAG Research Assistant</div>
    <div style="font-size: 12px; color: #8b949e; margin-top: 4px;">ReAct Agent · LangChain + LangGraph · ChromaDB · OpenAI</div>
</div>
""", unsafe_allow_html=True)

if not st.session_state.ready:
    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in [
        (c1, "🧠", "ReAct Agent", "LangGraph reasoning loop with dynamic tool selection"),
        (c2, "📚", "RAG Retrieval", "Semantic search over your documents via ChromaDB"),
        (c3, "🌐", "Web Search", "Tavily search for real-time information"),
    ]:
        with col:
            st.markdown(
                f'<div class="stat-box"><div style="font-size:26px;margin-bottom:8px;">{icon}</div>'
                f'<div style="font-weight:600;margin-bottom:4px;">{title}</div>'
                f'<div style="font-size:12px;color:#8b949e;">{desc}</div></div>',
                unsafe_allow_html=True,
            )
    st.info("Enter your OpenAI API key in the sidebar and click Initialize Agent to get started.")


def score_color(v):
    if v >= 0.8:
        return "#3fb950"
    elif v >= 0.6:
        return "#d29922"
    return "#f85149"


def tool_badges(calls):
    if not calls:
        return ""
    out = ""
    for c in calls:
        name = c.get("tool", "")
        if "knowledge" in name:
            out += '<span class="tool-tag kb">📚 KB</span>'
        elif "web" in name:
            out += '<span class="tool-tag web">🌐 Web</span>'
        else:
            out += '<span class="tool-tag sum">📝 Sum</span>'
    return f'<div style="margin-top:8px;">{out}</div>'


for msg in st.session_state.messages:
    role = msg["role"]
    css = "user" if role == "user" else "assistant"
    label = "YOU" if role == "user" else "ASSISTANT"
    badges = tool_badges(msg.get("tool_calls", [])) if role == "assistant" else ""

    st.markdown(
        f'<div class="msg {css}"><div class="label">{label}</div>{msg["content"]}{badges}</div>',
        unsafe_allow_html=True,
    )

    if role == "assistant" and msg.get("eval") and st.session_state.show_scores:
        e = msg["eval"]
        with st.expander("Answer quality scores"):
            for label_text, key in [
                ("Relevance", "answer_relevance"),
                ("Groundedness", "groundedness"),
                ("Context Use", "context_utilization"),
            ]:
                val = e.get(key, 0)
                color = score_color(val)
                st.markdown(
                    f'<div class="score-row">'
                    f'<div class="score-label"><span>{label_text}</span><span style="color:{color};font-weight:600;">{val:.0%}</span></div>'
                    f'<div class="score-track"><div class="score-fill" style="width:{val*100:.0f}%;background:{color};"></div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            overall = e.get("overall", 0)
            st.markdown(
                f'<div style="margin-top:8px;padding:8px;background:#1c2128;border-radius:6px;border:1px solid #30363d;">'
                f'<span style="font-size:12px;color:#8b949e;">Overall: </span>'
                f'<span style="font-weight:700;color:{score_color(overall)};">{overall:.0%}</span>'
                f'<div style="font-size:12px;color:#8b949e;margin-top:4px;">{e.get("reasoning","")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


if st.session_state.ready:
    user_input = st.chat_input("Ask a question...")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        history = []
        for m in st.session_state.messages[:-1]:
            if m["role"] == "user":
                history.append(HumanMessage(content=m["content"]))
            else:
                history.append(AIMessage(content=m["content"]))

        with st.status("Thinking...", expanded=True) as status:
            try:
                log = []
                box = st.empty()

                for step in st.session_state.agent.stream(user_input, history):
                    for _, output in step.items():
                        for msg in output.get("messages", []):
                            for tc in getattr(msg, "tool_calls", []):
                                q = tc["args"].get("query", "")
                                log.append(f"→ **{tc['name']}**: `{q[:80]}`")
                                box.markdown("\n\n".join(log))

                status.update(label="Done", state="complete", expanded=False)

                result = st.session_state.agent.invoke(user_input, history)
                answer = result["answer"]
                tool_calls = result["tool_calls_made"]

                eval_data = None
                if st.session_state.show_scores and st.session_state.evaluator:
                    try:
                        ev = st.session_state.evaluator.evaluate(user_input, answer)
                        eval_data = ev.dict()
                        st.session_state.score_history.append(eval_data.get("overall", 0))
                    except Exception:
                        pass

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "tool_calls": tool_calls,
                    "eval": eval_data,
                })

            except Exception as e:
                st.error(f"Agent error: {e}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"Something went wrong: {str(e)}",
                    "tool_calls": [],
                    "eval": None,
                })

        st.rerun()

else:
    st.chat_input("Initialize the agent first...", disabled=True)


if len(st.session_state.score_history) > 1:
    avg = sum(st.session_state.score_history) / len(st.session_state.score_history)
    st.divider()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="stat-box"><div class="val">{avg:.0%}</div><div class="lbl">Avg Quality</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-box"><div class="val">{len(st.session_state.messages)//2}</div><div class="lbl">Exchanges</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="stat-box"><div class="val">{max(st.session_state.score_history):.0%}</div><div class="lbl">Best Score</div></div>', unsafe_allow_html=True)
