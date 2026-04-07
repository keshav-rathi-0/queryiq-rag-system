"""
app.py — Advanced RAG · Premium SaaS UI
Dual-mode: OpenAI (paid) or local sentence-transformers + Ollama (free).
"""

import time
from typing import Optional

import streamlit as st
from streamlit import session_state as ss

from rag_pipeline import RAGPipeline, RAGResponse, SourceReference

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Lexis · Document Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Design system — two themes, toggled via ss.dark_mode
# ─────────────────────────────────────────────────────────────────────────────

DARK = {
    "bg":           "#0e1117",
    "surface":      "#161b27",
    "surface2":     "#1c2333",
    "border":       "#252f45",
    "border2":      "#2e3a55",
    "text":         "#e6edf3",
    "text2":        "#8b949e",
    "text3":        "#58636e",
    "accent":       "#3b82f6",
    "accent_soft":  "#1d3461",
    "accent_text":  "#93c5fd",
    "green":        "#10b981",
    "green_soft":   "#052e16",
    "amber":        "#f59e0b",
    "amber_soft":   "#2d1f00",
    "user_bubble":  "#1c2a3a",
    "ai_bubble":    "#161b27",
    "user_border":  "#2563eb",
    "ai_border":    "#252f45",
    "tag_bg":       "#1c2333",
    "shadow":       "rgba(0,0,0,0.4)",
}

LIGHT = {
    "bg":           "#f8fafc",
    "surface":      "#ffffff",
    "surface2":     "#f1f5f9",
    "border":       "#e2e8f0",
    "border2":      "#cbd5e1",
    "text":         "#0f172a",
    "text2":        "#475569",
    "text3":        "#94a3b8",
    "accent":       "#2563eb",
    "accent_soft":  "#dbeafe",
    "accent_text":  "#1d4ed8",
    "green":        "#059669",
    "green_soft":   "#ecfdf5",
    "amber":        "#d97706",
    "amber_soft":   "#fffbeb",
    "user_bubble":  "#eff6ff",
    "ai_bubble":    "#ffffff",
    "user_border":  "#3b82f6",
    "ai_border":    "#e2e8f0",
    "tag_bg":       "#f1f5f9",
    "shadow":       "rgba(0,0,0,0.07)",
}


def T() -> dict:
    return DARK if ss.get("dark_mode", True) else LIGHT


def inject_css():
    t = T()
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

html, body, [class*="css"] {{
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
    font-size: 14px;
    line-height: 1.6;
}}

/* ── App shell ─────────────────────────────────────────── */
.stApp {{
    background: {t['bg']};
    color: {t['text']};
}}
.block-container {{
    padding: 0 !important;
    max-width: 100% !important;
}}

/* ── Sidebar ────────────────────────────────────────────── */
[data-testid="stSidebar"] {{
    background: {t['surface']};
    border-right: 1px solid {t['border']};
    padding: 0;
}}
[data-testid="stSidebar"] > div:first-child {{
    padding: 0;
}}

/* ── Hide Streamlit chrome ───────────────────────────────── */
#MainMenu, footer, header {{ display: none !important; }}
[data-testid="stToolbar"] {{ display: none; }}

/* ── Inputs ─────────────────────────────────────────────── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div > div {{
    background: {t['surface2']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 8px !important;
    color: {t['text']} !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 13px !important;
    transition: border-color 0.15s;
}}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {{
    border-color: {t['accent']} !important;
    box-shadow: 0 0 0 3px {t['accent_soft']} !important;
    outline: none !important;
}}

/* ── Buttons ─────────────────────────────────────────────── */
.stButton > button {{
    background: {t['accent']} !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 13px !important;
    padding: 8px 16px !important;
    cursor: pointer !important;
    transition: opacity 0.15s, transform 0.1s !important;
    width: 100%;
}}
.stButton > button:hover {{ opacity: 0.88 !important; transform: translateY(-1px) !important; }}
.stButton > button:active {{ transform: translateY(0) !important; }}

/* ── Danger button ───────────────────────────────────────── */
.btn-danger button {{
    background: transparent !important;
    color: #ef4444 !important;
    border: 1px solid #ef4444 !important;
}}
.btn-danger button:hover {{ background: rgba(239,68,68,0.08) !important; }}

/* Ghost / secondary */
.btn-ghost button {{
    background: {t['surface2']} !important;
    color: {t['text2']} !important;
    border: 1px solid {t['border']} !important;
}}
.btn-ghost button:hover {{ background: {t['border']} !important; }}

/* ── Sliders ─────────────────────────────────────────────── */
.stSlider > div > div > div > div {{
    background: {t['accent']} !important;
}}

/* ── Toggle ──────────────────────────────────────────────── */
.stCheckbox > label, .stToggle > label {{
    color: {t['text2']} !important;
    font-size: 13px !important;
}}

/* ── File uploader ───────────────────────────────────────── */
[data-testid="stFileUploader"] {{
    background: {t['surface2']};
    border: 1.5px dashed {t['border2']};
    border-radius: 10px;
    padding: 4px;
}}
[data-testid="stFileUploader"] label {{
    color: {t['text2']} !important;
    font-size: 13px !important;
}}

/* ── Progress ────────────────────────────────────────────── */
.stProgress > div > div {{
    background: {t['accent']} !important;
    border-radius: 4px;
}}

/* ── Expander ────────────────────────────────────────────── */
.streamlit-expanderHeader {{
    background: {t['surface2']} !important;
    border: 1px solid {t['border']} !important;
    border-radius: 8px !important;
    color: {t['text2']} !important;
    font-size: 12px !important;
    font-weight: 500 !important;
}}
.streamlit-expanderContent {{
    background: {t['surface']} !important;
    border: 1px solid {t['border']} !important;
    border-top: none !important;
    border-radius: 0 0 8px 8px !important;
}}

/* ── Select box ──────────────────────────────────────────── */
[data-baseweb="select"] {{
    background: {t['surface2']} !important;
}}
[data-baseweb="select"] > div {{
    background: {t['surface2']} !important;
    border-color: {t['border']} !important;
    border-radius: 8px !important;
    color: {t['text']} !important;
}}

/* ── Chat input ──────────────────────────────────────────── */
[data-testid="stChatInput"] {{
    background: {t['surface']} !important;
    border: 1px solid {t['border2']} !important;
    border-radius: 12px !important;
}}
[data-testid="stChatInput"] textarea {{
    color: {t['text']} !important;
    background: transparent !important;
}}
[data-testid="stChatInput"] button {{
    background: {t['accent']} !important;
    border-radius: 8px !important;
}}

/* ── Scrollbar ───────────────────────────────────────────── */
::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: {t['border2']}; border-radius: 99px; }}

/* ── Alert overrides ─────────────────────────────────────── */
.stAlert {{ border-radius: 8px !important; font-size: 13px !important; }}

/* ── Metric ──────────────────────────────────────────────── */
[data-testid="stMetric"] {{
    background: {t['surface2']};
    border: 1px solid {t['border']};
    border-radius: 10px;
    padding: 12px 16px;
}}
[data-testid="stMetricLabel"] {{ color: {t['text2']} !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: 0.06em; }}
[data-testid="stMetricValue"] {{ color: {t['text']} !important; font-size: 22px !important; font-weight: 600 !important; }}

/* ── Divider ─────────────────────────────────────────────── */
hr {{ border-color: {t['border']} !important; }}

/* ── Spinner ─────────────────────────────────────────────── */
[data-testid="stSpinner"] > div {{
    border-top-color: {t['accent']} !important;
}}

/* ── Typing animation ────────────────────────────────────── */
@keyframes blink {{
    0%, 80%, 100% {{ opacity: 0; }}
    40% {{ opacity: 1; }}
}}
.typing-dot {{
    display: inline-block;
    width: 6px; height: 6px;
    background: {t['text3']};
    border-radius: 50%;
    animation: blink 1.2s infinite;
    margin: 0 2px;
}}
.typing-dot:nth-child(2) {{ animation-delay: 0.2s; }}
.typing-dot:nth-child(3) {{ animation-delay: 0.4s; }}

</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────────────────────────────────────

def init_session():
    defaults = {
        "pipeline": None,
        "ready": False,
        "messages": [],
        "documents": {},
        "active_filter": None,
        "dark_mode": True,
        "thinking": False,
    }
    for k, v in defaults.items():
        if k not in ss:
            ss[k] = v

init_session()
inject_css()


# ─────────────────────────────────────────────────────────────────────────────
# Component helpers
# ─────────────────────────────────────────────────────────────────────────────

def mode_badge_html(mode: str, label: str) -> str:
    t = T()
    if mode == "openai":
        color, bg, dot = t["accent"], t["accent_soft"], t["accent"]
    elif mode == "ollama":
        color, bg, dot = t["amber"], t["amber_soft"], t["amber"]
    else:
        color, bg, dot = t["green"], t["green_soft"], t["green"]
    return f"""
    <div style="display:inline-flex;align-items:center;gap:7px;
        background:{bg};border:1px solid {color}30;border-radius:20px;
        padding:5px 12px;font-size:11.5px;font-weight:500;color:{color};">
      <span style="width:7px;height:7px;border-radius:50%;background:{dot};
        box-shadow:0 0 5px {dot}80;flex-shrink:0;"></span>
      {label}
    </div>"""


def sidebar_label(text: str):
    t = T()
    st.markdown(f"""
    <p style="font-size:10.5px;font-weight:600;letter-spacing:0.08em;
        text-transform:uppercase;color:{t['text3']};margin:20px 0 8px 0;">
      {text}
    </p>""", unsafe_allow_html=True)


def card(content_fn, padding="20px", margin_bottom="12px"):
    t = T()
    st.markdown(f"""<div style="background:{t['surface']};border:1px solid {t['border']};
        border-radius:12px;padding:{padding};margin-bottom:{margin_bottom};
        box-shadow:0 1px 4px {t['shadow']};">""", unsafe_allow_html=True)
    content_fn()
    st.markdown("</div>", unsafe_allow_html=True)


def pill(text: str, color_key: str = "accent"):
    t = T()
    c = t[color_key]
    return f"""<span style="display:inline-block;background:{c}18;color:{c};
        border:1px solid {c}30;border-radius:20px;padding:2px 10px;
        font-size:11.5px;font-weight:500;margin:2px 3px;">{text}</span>"""


def tag_html(label: str, value: str) -> str:
    t = T()
    return f"""<span style="font-size:11px;color:{t['text3']};">{label}</span>
        <span style="font-size:12px;color:{t['text2']};font-weight:500;"> {value}</span>"""


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    t = T()
    with st.sidebar:
        # ── Wordmark ──────────────────────────────────────────────────────────
        st.markdown(f"""
        <div style="padding:24px 20px 16px;border-bottom:1px solid {t['border']};">
          <div style="display:flex;align-items:center;justify-content:space-between;">
            <div>
              <div style="font-size:18px;font-weight:700;color:{t['text']};
                  letter-spacing:-0.03em;">◈ Lexis</div>
              <div style="font-size:11px;color:{t['text3']};margin-top:2px;
                  letter-spacing:0.04em;">DOCUMENT INTELLIGENCE</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Theme toggle ───────────────────────────────────────────────────────
        with st.container():
            st.markdown('<div style="padding:0 16px;">', unsafe_allow_html=True)
            col_a, col_b = st.columns([3, 2])
            with col_a:
                st.markdown(f'<p style="font-size:12px;color:{t["text2"]};padding-top:10px;">Theme</p>', unsafe_allow_html=True)
            with col_b:
                new_mode = st.toggle("Dark", value=ss.dark_mode, key="theme_toggle", label_visibility="collapsed")
                if new_mode != ss.dark_mode:
                    ss.dark_mode = new_mode
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f'<div style="border-top:1px solid {t["border"]};"></div>', unsafe_allow_html=True)

        # ── Configuration ─────────────────────────────────────────────────────
        with st.container():
            st.markdown('<div style="padding:0 16px;">', unsafe_allow_html=True)
            sidebar_label("Configuration")

            api_key = st.text_input(
                "OpenAI API Key",
                type="password",
                placeholder="sk-…  (leave blank for free local mode)",
                help="Leave empty to use free local models (sentence-transformers + Ollama).",
                label_visibility="collapsed",
            )

            with st.expander("⚙ Advanced settings"):
                llm_model = st.selectbox("LLM", ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"], index=0)
                embed_model = st.selectbox("Embedding", ["text-embedding-3-small", "text-embedding-3-large"], index=0)
                ollama_model = st.text_input("Ollama model", value="mistral", help="Used when Ollama is detected locally")
                chunk_size = st.slider("Chunk size", 400, 1600, 800, 100)
                chunk_overlap = st.slider("Chunk overlap", 50, 300, 150, 25)
                top_k = st.slider("Retrieve top-K", 5, 25, 15)
                rerank_k = st.slider("Rerank top-K", 2, 10, 5)
                n_queries = st.slider("Query variants", 1, 6, 3)
                col1, col2, col3 = st.columns(3)
                with col1:
                    use_reranking = st.toggle("Rerank", True)
                with col2:
                    use_mq = st.toggle("Multi-Q", True)
                with col3:
                    use_hybrid = st.toggle("Hybrid", True)

            if st.button("Initialize System", use_container_width=True):
                with st.spinner("Starting up…"):
                    try:
                        ss.pipeline = RAGPipeline(
                            api_key=api_key,
                            embedding_model=embed_model,
                            llm_model=llm_model,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            retrieval_top_k=top_k,
                            rerank_top_k=rerank_k,
                            n_query_variants=n_queries,
                            use_reranking=use_reranking,
                            use_multi_query=use_mq,
                            use_hybrid=use_hybrid,
                            ollama_model=ollama_model,
                        )
                        ss.ready = True
                        ss.messages = []
                        ss.documents = {}
                        ss.active_filter = None
                        st.rerun()
                    except Exception as e:
                        st.error(f"Init failed: {e}")

            st.markdown('</div>', unsafe_allow_html=True)

        # ── Mode indicator ────────────────────────────────────────────────────
        if ss.ready and ss.pipeline:
            st.markdown(f'<div style="padding:8px 16px;">', unsafe_allow_html=True)
            st.markdown(
                mode_badge_html(ss.pipeline.mode, ss.pipeline.mode_label),
                unsafe_allow_html=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f'<div style="border-top:1px solid {t["border"]};"></div>', unsafe_allow_html=True)

        # ── Documents ─────────────────────────────────────────────────────────
        if ss.ready:
            with st.container():
                st.markdown('<div style="padding:0 16px;">', unsafe_allow_html=True)
                sidebar_label("Documents")

                uploaded = st.file_uploader(
                    "Upload",
                    type=["pdf", "txt", "md", "rst"],
                    accept_multiple_files=True,
                    label_visibility="collapsed",
                )

                if uploaded:
                    for f in uploaded:
                        if f.name not in ss.documents:
                            btn_label = f"+ Load  {f.name[:24]}{'…' if len(f.name)>24 else ''}"
                            if st.button(btn_label, key=f"load_{f.name}", use_container_width=True):
                                prog = st.progress(0)
                                stat = st.empty()
                                def cb(p, m): prog.progress(p); stat.text(m)
                                try:
                                    result = ss.pipeline.ingest_document(f.read(), f.name, cb)
                                    ss.documents[f.name] = result
                                    prog.empty(); stat.empty()
                                    st.rerun()
                                except Exception as e:
                                    prog.empty(); stat.empty()
                                    st.error(str(e))

                # Loaded document list
                if ss.documents:
                    for fname, meta in list(ss.documents.items()):
                        short = fname[:22] + "…" if len(fname) > 22 else fname
                        is_active = ss.active_filter == fname
                        border_color = t['accent'] if is_active else t['border']
                        st.markdown(f"""
                        <div style="background:{t['surface2']};border:1px solid {border_color};
                            border-radius:9px;padding:10px 12px;margin:5px 0;
                            cursor:pointer;transition:border-color 0.15s;">
                          <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span style="font-size:12.5px;font-weight:500;color:{t['text']};
                                overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
                                max-width:140px;" title="{fname}">📄 {short}</span>
                            <span style="font-size:10.5px;color:{t['text3']};white-space:nowrap;">
                              {meta.get('chunk_count','?')} chunks</span>
                          </div>
                          <div style="font-size:10.5px;color:{t['text3']};margin-top:3px;">
                            {meta.get('pages','?')} pages · {meta.get('file_type','?').upper()}</div>
                        </div>""", unsafe_allow_html=True)

                        c1, c2 = st.columns([1, 1])
                        with c1:
                            label = "✓ Active" if is_active else "Filter"
                            if st.button(label, key=f"flt_{fname}", use_container_width=True):
                                ss.active_filter = None if is_active else fname
                                st.rerun()
                        with c2:
                            with st.container():
                                st.markdown('<div class="btn-danger">', unsafe_allow_html=True)
                                if st.button("Remove", key=f"rm_{fname}", use_container_width=True):
                                    ss.pipeline.remove_document(fname)
                                    del ss.documents[fname]
                                    if ss.active_filter == fname:
                                        ss.active_filter = None
                                    st.rerun()
                                st.markdown('</div>', unsafe_allow_html=True)

                # ── Summarise ─────────────────────────────────────────────────
                if ss.documents:
                    sidebar_label("Summarize")
                    sum_target = st.selectbox(
                        "Pick document",
                        list(ss.documents.keys()),
                        key="sum_target",
                        label_visibility="collapsed",
                    )
                    with st.container():
                        st.markdown('<div class="btn-ghost">', unsafe_allow_html=True)
                        if st.button("Generate Summary", use_container_width=True, key="do_summary"):
                            with st.spinner("Summarizing…"):
                                try:
                                    summary = ss.pipeline.summarize_document(sum_target)
                                    ss.messages.append({
                                        "role": "assistant",
                                        "content": f"**📋 Summary — *{sum_target}***\n\n{summary}",
                                        "sources": [],
                                        "meta": {},
                                    })
                                    st.rerun()
                                except Exception as e:
                                    st.error(str(e))
                        st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown(f'<div style="border-top:1px solid {t["border"]};"></div>', unsafe_allow_html=True)

        # ── Bottom controls ───────────────────────────────────────────────────
        with st.container():
            st.markdown('<div style="padding:12px 16px;">', unsafe_allow_html=True)
            with st.container():
                st.markdown('<div class="btn-ghost">', unsafe_allow_html=True)
                if st.button("🗑  Clear conversation", use_container_width=True):
                    ss.messages = []
                    if ss.pipeline:
                        ss.pipeline.clear_history()
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)

            # Stats
            if ss.ready and ss.pipeline:
                stats = ss.pipeline.get_stats()
                st.markdown(f"""
                <div style="margin-top:12px;display:flex;gap:8px;">
                  <div style="flex:1;background:{t['surface2']};border:1px solid {t['border']};
                      border-radius:8px;padding:8px;text-align:center;">
                    <div style="font-size:18px;font-weight:600;color:{t['text']};">
                      {stats['total_documents']}</div>
                    <div style="font-size:10px;color:{t['text3']};text-transform:uppercase;
                        letter-spacing:0.06em;">Docs</div>
                  </div>
                  <div style="flex:1;background:{t['surface2']};border:1px solid {t['border']};
                      border-radius:8px;padding:8px;text-align:center;">
                    <div style="font-size:18px;font-weight:600;color:{t['text']};">
                      {stats['total_chunks']}</div>
                    <div style="font-size:10px;color:{t['text3']};text-transform:uppercase;
                        letter-spacing:0.06em;">Chunks</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Chat message renderer
# ─────────────────────────────────────────────────────────────────────────────

def render_message(msg: dict):
    t = T()
    role = msg["role"]
    content = msg["content"]
    sources = msg.get("sources", [])
    meta = msg.get("meta", {})

    if role == "user":
        # Right-aligned user bubble
        st.markdown(f"""
        <div style="display:flex;justify-content:flex-end;margin:16px 0 4px;">
          <div style="max-width:72%;background:{t['user_bubble']};
              border:1px solid {t['user_border']}22;border-radius:16px 16px 4px 16px;
              padding:12px 16px;box-shadow:0 1px 3px {t['shadow']};">
            <div style="font-size:10px;font-weight:600;letter-spacing:0.07em;
                text-transform:uppercase;color:{t['accent']};margin-bottom:6px;">You</div>
            <div style="color:{t['text']};font-size:13.5px;line-height:1.65;
                white-space:pre-wrap;">{content}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        # Left-aligned assistant bubble
        st.markdown(f"""
        <div style="display:flex;justify-content:flex-start;margin:16px 0 4px;">
          <div style="max-width:82%;background:{t['ai_bubble']};
              border:1px solid {t['ai_border']};border-radius:16px 16px 16px 4px;
              padding:12px 16px;box-shadow:0 1px 3px {t['shadow']};">
            <div style="font-size:10px;font-weight:600;letter-spacing:0.07em;
                text-transform:uppercase;color:{t['green']};margin-bottom:6px;">◈ Lexis</div>
            <div style="color:{t['text']};font-size:13.5px;line-height:1.7;">
        """, unsafe_allow_html=True)
        st.markdown(content)
        st.markdown("</div></div></div>", unsafe_allow_html=True)

        # Sources expander
        if sources:
            with st.expander(f"  📚  {len(sources)} source{'s' if len(sources)>1 else ''} referenced", expanded=False):
                for i, src in enumerate(sources):
                    score_pct = int(src.relevance_score * 100)
                    score_bar_width = max(4, score_pct)
                    st.markdown(f"""
                    <div style="background:{t['surface2']};border:1px solid {t['border']};
                        border-left:3px solid {t['accent']};border-radius:8px;
                        padding:12px 14px;margin:6px 0;">
                      <div style="display:flex;justify-content:space-between;
                          align-items:center;margin-bottom:8px;">
                        <div>
                          <span style="font-family:'JetBrains Mono',monospace;font-size:11.5px;
                              font-weight:500;color:{t['accent']};">📄 {src.source}</span>
                          <span style="font-size:11px;color:{t['text3']};margin-left:8px;">
                            page {src.page_number}</span>
                        </div>
                        <div style="display:flex;align-items:center;gap:6px;">
                          <div style="width:50px;height:4px;background:{t['border']};
                              border-radius:2px;overflow:hidden;">
                            <div style="width:{score_bar_width}%;height:100%;
                                background:{t['accent']};border-radius:2px;"></div>
                          </div>
                          <span style="font-size:11px;color:{t['text3']};
                              font-family:'JetBrains Mono',monospace;">{score_pct}%</span>
                        </div>
                      </div>
                      <div style="font-size:12px;color:{t['text2']};line-height:1.55;
                          font-style:italic;border-top:1px solid {t['border']};
                          padding-top:8px;">"{src.snippet}"</div>
                    </div>
                    """, unsafe_allow_html=True)

        # Expanded queries pills
        expanded = meta.get("expanded_queries", [])
        if len(expanded) > 1:
            with st.expander("  🔍  Query expansion", expanded=False):
                pills_html = "".join(pill(q) for q in expanded)
                st.markdown(f'<div style="padding:6px 0;">{pills_html}</div>', unsafe_allow_html=True)

        # Timing
        r_ms = meta.get("retrieval_ms", 0)
        g_ms = meta.get("generation_ms", 0)
        if r_ms or g_ms:
            st.markdown(f"""
            <div style="font-size:10.5px;color:{t['text3']};text-align:right;
                font-family:'JetBrains Mono',monospace;margin-top:4px;
                padding-right:4px;">
              retrieval {r_ms:.0f} ms · generation {g_ms:.0f} ms
            </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main content area
# ─────────────────────────────────────────────────────────────────────────────

def render_main():
    t = T()

    # Outer padded container
    st.markdown(f'<div style="padding:28px 36px 100px;max-width:960px;margin:0 auto;">', unsafe_allow_html=True)

    # ── Top bar ───────────────────────────────────────────────────────────────
    col_title, col_mode = st.columns([3, 1])
    with col_title:
        st.markdown(f"""
        <div style="margin-bottom:4px;">
          <span style="font-size:22px;font-weight:700;color:{t['text']};
              letter-spacing:-0.03em;">Document Intelligence</span>
          <span style="font-size:12px;color:{t['text3']};margin-left:10px;
              vertical-align:middle;">Advanced RAG</span>
        </div>
        """, unsafe_allow_html=True)
    with col_mode:
        if ss.ready and ss.pipeline:
            st.markdown(
                f'<div style="text-align:right;padding-top:4px;">'
                + mode_badge_html(ss.pipeline.mode, ss.pipeline.mode_label)
                + '</div>',
                unsafe_allow_html=True,
            )

    st.markdown(f'<div style="border-bottom:1px solid {t["border"]};margin:16px 0 20px;"></div>', unsafe_allow_html=True)

    # ── Not-ready state ───────────────────────────────────────────────────────
    if not ss.ready:
        st.markdown(f"""
        <div style="background:{t['surface']};border:1px solid {t['border']};
            border-radius:16px;padding:48px 36px;text-align:center;
            margin:60px auto;max-width:520px;
            box-shadow:0 2px 16px {t['shadow']};">
          <div style="font-size:36px;margin-bottom:16px;">◈</div>
          <div style="font-size:20px;font-weight:600;color:{t['text']};margin-bottom:10px;">
            Welcome to Lexis</div>
          <div style="color:{t['text2']};font-size:13.5px;line-height:1.6;max-width:380px;margin:0 auto;">
            Initialize the system from the sidebar. Add an OpenAI key for full AI power,
            or leave it blank to use <strong style="color:{t['green']};">free local models</strong>.
          </div>
          <div style="margin-top:24px;display:flex;justify-content:center;gap:16px;flex-wrap:wrap;">
            {pill('Multi-query retrieval', 'accent')}
            {pill('LLM reranking', 'accent')}
            {pill('Hybrid search', 'accent')}
            {pill('Source attribution', 'accent')}
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # ── No documents ──────────────────────────────────────────────────────────
    if not ss.documents:
        st.markdown(f"""
        <div style="background:{t['surface']};border:1.5px dashed {t['border2']};
            border-radius:16px;padding:48px 36px;text-align:center;
            margin:60px auto;max-width:440px;">
          <div style="font-size:32px;margin-bottom:14px;">📂</div>
          <div style="font-size:17px;font-weight:600;color:{t['text']};margin-bottom:8px;">
            No documents loaded</div>
          <div style="color:{t['text2']};font-size:13px;">
            Upload PDFs or text files using the sidebar to begin.
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        return

    # ── Active filter banner ──────────────────────────────────────────────────
    if ss.active_filter:
        st.markdown(f"""
        <div style="background:{t['accent_soft']};border:1px solid {t['accent']}30;
            border-radius:8px;padding:9px 14px;margin-bottom:16px;
            display:flex;align-items:center;gap:8px;font-size:12.5px;">
          <span style="color:{t['accent']};">🔎</span>
          <span style="color:{t['accent_text']};">Filtering to: <strong>{ss.active_filter}</strong></span>
        </div>
        """, unsafe_allow_html=True)

    # ── Chat history ──────────────────────────────────────────────────────────
    if not ss.messages:
        st.markdown(f"""
        <div style="text-align:center;padding:48px 0 24px;color:{t['text3']};font-size:13px;">
          Ask a question about your documents to get started.
        </div>
        """, unsafe_allow_html=True)

    for msg in ss.messages:
        render_message(msg)

    # Typing indicator when processing
    if ss.get("thinking"):
        st.markdown(f"""
        <div style="display:flex;justify-content:flex-start;margin:16px 0;">
          <div style="background:{t['ai_bubble']};border:1px solid {t['ai_border']};
              border-radius:16px 16px 16px 4px;padding:14px 18px;">
            <div style="font-size:10px;font-weight:600;letter-spacing:0.07em;
                text-transform:uppercase;color:{t['green']};margin-bottom:8px;">◈ Lexis</div>
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Chat input (pinned at bottom by Streamlit) ────────────────────────────
    user_input = st.chat_input(
        placeholder="Ask a question about your documents…",
        disabled=not ss.ready or not ss.documents,
    )

    if user_input and user_input.strip():
        ss.messages.append({"role": "user", "content": user_input, "sources": [], "meta": {}})
        ss.thinking = True
        st.rerun()

    # ── Process pending question ──────────────────────────────────────────────
    if ss.get("thinking") and ss.messages and ss.messages[-1]["role"] == "user":
        last_q = ss.messages[-1]["content"]
        with st.spinner(""):
            try:
                response: RAGResponse = ss.pipeline.query(
                    user_question=last_q,
                    filter_source=ss.active_filter,
                )
                ss.messages.append({
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources,
                    "meta": {
                        "expanded_queries": response.expanded_queries,
                        "retrieval_ms": response.retrieval_time_ms,
                        "generation_ms": response.generation_time_ms,
                        "chunks_retrieved": response.chunk_count_retrieved,
                    },
                })
            except Exception as e:
                ss.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ **Error:** {e}",
                    "sources": [],
                    "meta": {},
                })
        ss.thinking = False
        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

render_sidebar()
render_main()
