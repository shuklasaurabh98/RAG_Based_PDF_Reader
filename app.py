"""
RAG PDF Agent - Streamlit UI (no API key UI, no Gemini branding)
Run with: streamlit run app.py
Set env var: export GEMINI_API_KEY=AIza...
"""

import os
import streamlit as st
from rag_engine import RAGAgent

# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="PDF RAG Agent",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Sora:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
.stApp { background: #0d1117; color: #e6edf3; }

[data-testid="stSidebar"] {
    background: #161b22 !important;
    border-right: 1px solid #30363d;
}

h1, h2, h3 { font-family: 'Sora', sans-serif; font-weight: 700; }

.chat-user {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 12px 12px 4px 12px;
    padding: 14px 18px;
    margin: 8px 0 8px 60px;
    font-size: 0.95rem;
    line-height: 1.6;
    color: #e6edf3;
}
.chat-assistant {
    background: #0d2137;
    border: 1px solid #1f6feb;
    border-radius: 12px 12px 12px 4px;
    padding: 14px 18px;
    margin: 8px 60px 8px 0;
    font-size: 0.95rem;
    line-height: 1.6;
    color: #cdd9e5;
}
.chat-label-user {
    text-align: right;
    font-size: 0.72rem;
    color: #8b949e;
    margin-bottom: 2px;
    font-family: 'JetBrains Mono', monospace;
}
.chat-label-bot {
    text-align: left;
    font-size: 0.72rem;
    color: #1f6feb;
    margin-bottom: 2px;
    font-family: 'JetBrains Mono', monospace;
}
.source-badge {
    display: inline-block;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 0.72rem;
    font-family: 'JetBrains Mono', monospace;
    color: #8b949e;
    margin: 2px 3px;
}
.stat-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 12px 16px;
    margin: 6px 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #8b949e;
}
.stat-card span { color: #58a6ff; font-weight: 600; }
.status-ready {
    background: #0d2d0d;
    border: 1px solid #238636;
    color: #3fb950;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
    display: inline-block;
}
.status-idle {
    background: #2d1a0d;
    border: 1px solid #9e6a03;
    color: #d29922;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
    display: inline-block;
}
.stTextInput > div > div > input {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    color: #e6edf3 !important;
    font-family: 'Sora', sans-serif !important;
}
.stTextInput > div > div > input:focus {
    border-color: #1f6feb !important;
    box-shadow: 0 0 0 2px rgba(31,111,235,0.2) !important;
}
.stButton > button {
    background: #1f6feb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Sora', sans-serif !important;
    font-weight: 600 !important;
    padding: 8px 20px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover { background: #388bfd !important; transform: translateY(-1px); }
[data-testid="stFileUploader"] {
    background: #161b22 !important;
    border: 1px dashed #30363d !important;
    border-radius: 10px !important;
}
hr { border-color: #30363d; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ─────────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "agent":        None,
        "pdf_loaded":   False,
        "pdf_stats":    {},
        "chat_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─── Init agent from env var ──────────────────────────────────────────────────

if st.session_state.agent is None:
    api_key = os.environ.get("GEMINI_API_KEY", "AIzaSyCBr2yC06_K0Ob-5-X4p8dbYfFNmFxSbqU")
    if api_key:
        st.session_state.agent = RAGAgent(api_key)


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📄 PDF RAG Agent")
    st.markdown("<span style='color:#484f58;font-size:0.8rem;font-family:monospace;'>Document Q&A · v1.0</span>", unsafe_allow_html=True)
    st.markdown("---")

    if st.session_state.agent is None:
        st.error("GEMINI_API_KEY environment variable not set.\n\nRun:\n```\nexport GEMINI_API_KEY=AIza...\n```")
    else:
        st.markdown("### 📁 Upload PDF")
        uploaded_file = st.file_uploader(
            "Drop your PDF here",
            type=["pdf"],
            label_visibility="collapsed",
        )

        if uploaded_file:
            if st.button("⚡ Process PDF", use_container_width=True):
                progress_placeholder = st.empty()
                try:
                    pdf_bytes = uploaded_file.read()
                    steps = []

                    def on_progress(msg):
                        steps.append(msg)
                        progress_placeholder.markdown(
                            "\n".join(f"`{s}`" for s in steps[-3:])
                        )

                    with st.spinner(""):
                        stats = st.session_state.agent.ingest_pdf(pdf_bytes, on_progress)

                    st.session_state.pdf_loaded   = True
                    st.session_state.pdf_stats    = stats
                    st.session_state.chat_history = []
                    progress_placeholder.empty()
                    st.success("PDF loaded successfully!")

                except Exception as e:
                    st.error(f"Error: {e}")

        if st.session_state.pdf_loaded:
            st.markdown("---")
            st.markdown("### 📊 Document Info")
            s = st.session_state.pdf_stats
            st.markdown(f"""
            <div class="stat-card">📖 Title: <span>{s.get('title','—')[:28]}</span></div>
            <div class="stat-card">✍️ Author: <span>{s.get('author','—')[:28]}</span></div>
            <div class="stat-card">📑 Pages: <span>{s.get('pages','—')}</span></div>
            <div class="stat-card">🧩 Chunks: <span>{s.get('total_chunks','—')}</span></div>
            <div class="stat-card">🔤 Characters: <span>{s.get('char_count',0):,}</span></div>
            <div class="stat-card">📐 Vector dim: <span>{s.get('vector_dim','—')}</span></div>
            """, unsafe_allow_html=True)

            if st.button("🗑️ Reset Document", use_container_width=True):
                st.session_state.agent.reset()
                st.session_state.pdf_loaded   = False
                st.session_state.pdf_stats    = {}
                st.session_state.chat_history = []
                st.rerun()

    st.markdown("---")
    if st.session_state.pdf_loaded:
        st.markdown('<span class="status-ready">● Agent Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-idle">● Awaiting PDF</span>', unsafe_allow_html=True)

    st.markdown("""
    <br>
    <div style="font-size:0.72rem; color:#484f58; font-family:'JetBrains Mono',monospace;">
    RAG stack: PyMuPDF + NumPy<br>
    Embeddings: text-embedding-004<br>
    LLM: gemini-1.5-flash
    </div>
    """, unsafe_allow_html=True)


# ─── Main Area ────────────────────────────────────────────────────────────────

col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown("# 📚 PDF RAG Agent")
    st.markdown(
        "<span style='color:#8b949e;font-size:0.9rem;'>"
        "Ask questions about your uploaded PDF — answers are grounded strictly in document content."
        "</span>",
        unsafe_allow_html=True,
    )
with col_status:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.session_state.pdf_loaded:
        st.markdown('<span class="status-ready">● Active</span>', unsafe_allow_html=True)

st.markdown("---")

# ── Chat History ──────────────────────────────────────────────────────────────

with st.container():
    if not st.session_state.chat_history:
        if st.session_state.agent is None:
            st.error("Set the `GEMINI_API_KEY` environment variable and restart the app.")
        elif not st.session_state.pdf_loaded:
            st.info("👈 Upload a PDF and click **Process PDF** to get started.")
        else:
            st.markdown("""
            <div style="text-align:center;padding:60px 0;color:#484f58;">
                <div style="font-size:3rem;margin-bottom:16px;">💬</div>
                <div style="font-size:1.1rem;color:#8b949e;">Document ready. Ask anything about the PDF.</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown('<div class="chat-label-user">You</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="chat-user">{msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="chat-label-bot">🤖 Agent</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="chat-assistant">{msg["content"]}</div>', unsafe_allow_html=True)
                if msg.get("sources"):
                    badges = "".join(
                        f'<span class="source-badge">📄 p.{s["page"]} · {s["score"]:.2f}</span>'
                        for s in msg["sources"]
                    )
                    st.markdown(
                        f'<div style="margin:4px 60px 16px 0;">Sources: {badges}</div>',
                        unsafe_allow_html=True,
                    )

# ── Input ─────────────────────────────────────────────────────────────────────

st.markdown("---")

if st.session_state.pdf_loaded:
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        user_question = st.text_input(
            "Ask a question",
            placeholder="e.g. What is the main conclusion of the document?",
            label_visibility="collapsed",
            key="question_input",
        )
    with col_btn:
        ask_clicked = st.button("Send →", use_container_width=True)

    eg_cols = st.columns(4)
    examples = ["Summarise this document", "What are the key findings?", "List all mentioned authors", "What methodology was used?"]
    for i, ex in enumerate(examples):
        with eg_cols[i]:
            if st.button(ex, key=f"ex_{i}"):
                user_question = ex
                ask_clicked   = True

    if ask_clicked and user_question and user_question.strip():
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.spinner("Retrieving and generating answer…"):
            try:
                result = st.session_state.agent.query(user_question)
                st.session_state.chat_history.append({
                    "role":    "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as e:
                st.session_state.chat_history.append({
                    "role": "assistant", "content": f"⚠️ Error: {e}", "sources": [],
                })
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.session_state.agent.history = []
            st.rerun()
else:
    st.markdown(
        "<div style='color:#484f58;text-align:center;padding:20px;'>"
        "Upload and process a PDF to start chatting."
        "</div>",
        unsafe_allow_html=True,
    )