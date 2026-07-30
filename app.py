"""
AI PDF Chatbot - Streamlit Edition
RAG-powered PDF chat with OpenAI embeddings + numpy similarity search.
"""

import os
import re
import json
import hashlib
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional

import streamlit as st
import numpy as np
import pdfplumber
from PyPDF2 import PdfReader
import openai
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM CSS
# =============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #fafafa 0%, #f5f5f5 100%); }

    .stButton > button {
        background: linear-gradient(135deg, #E53935 0%, #C62828 100%) !important;
        color: white !important; border: none !important; border-radius: 12px !important;
        font-weight: 600 !important; transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(229, 57, 53, 0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(229, 57, 53, 0.4) !important;
    }
    .stButton > button[kind="secondary"] {
        background: rgba(229, 57, 53, 0.1) !important; color: #E53935 !important;
        border: 1px solid rgba(229, 57, 53, 0.3) !important; box-shadow: none !important;
    }

    .user-msg {
        background: linear-gradient(135deg, #E53935 0%, #C62828 100%) !important;
        color: white !important; padding: 1rem 1.25rem !important;
        border-radius: 18px 18px 4px 18px !important; margin: 0.5rem 0 0.5rem auto !important;
        max-width: 80% !important; box-shadow: 0 4px 15px rgba(229, 57, 53, 0.2) !important;
    }
    .assistant-msg {
        background: rgba(255, 255, 255, 0.9) !important; backdrop-filter: blur(20px) !important;
        border: 1px solid rgba(229, 57, 53, 0.1) !important;
        padding: 1rem 1.25rem !important; border-radius: 18px 18px 18px 4px !important;
        margin: 0.5rem auto 0.5rem 0 !important; max-width: 85% !important;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05) !important;
    }
    .metric-box {
        background: rgba(255,255,255,0.8); backdrop-filter: blur(20px);
        border: 1px solid rgba(229,57,53,0.1); border-radius: 16px;
        padding: 1.5rem; text-align: center; box-shadow: 0 4px 20px rgba(0,0,0,0.05);
    }
    .metric-num { font-size: 2rem; font-weight: 700; color: #E53935; }
    .metric-label { font-size: 0.875rem; color: #666; margin-top: 0.25rem; }
    .doc-card {
        background: rgba(255,255,255,0.9); border: 1px solid rgba(229,57,53,0.08);
        border-radius: 14px; padding: 1rem; margin-bottom: 0.75rem;
        transition: all 0.3s ease; cursor: pointer;
    }
    .doc-card:hover { border-color: rgba(229,57,53,0.3); box-shadow: 0 8px 25px rgba(229,57,53,0.1); }
    .doc-card.sel { border-color: #E53935; background: rgba(229,57,53,0.05); }

    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(229,57,53,0.3); border-radius: 3px; }

    .stProgress > div > div > div { background: linear-gradient(90deg, #E53935, #FF5252) !important; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# SESSION STATE
# =============================================================================
def init_state():
    defaults = {
        "docs": {}, "selected": [], "history": [],
        "chunks": [], "client": None, "api_key": "",
        "upload_key": 0, "processing": False,
        "tokens": 0, "queries": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# =============================================================================
# HELPERS
# =============================================================================
def get_client() -> Optional[openai.OpenAI]:
    key = st.session_state.api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        return None
    if st.session_state.client is None:
        st.session_state.client = openai.OpenAI(api_key=key)
    return st.session_state.client


def extract_pdf(file_bytes: bytes) -> Tuple[List[Dict], int]:
    """Extract text from PDF page by page."""
    pages = []
    try:
        import io
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                text = re.sub(r'\s+', ' ', text).strip()
                if text:
                    pages.append({"page": i + 1, "text": text})
        return pages, len(pdf.pages)
    except Exception as e:
        st.error(f"PDF error: {e}")
        return [], 0


def chunk_text(pages: List[Dict], size: int = 800, overlap: int = 150) -> List[Dict]:
    """Split pages into overlapping chunks."""
    chunks = []
    idx = 0
    for p in pages:
        text = p["text"]
        page = p["page"]
        if len(text) <= size:
            if text:
                chunks.append({"id": f"c{idx}", "page": page, "text": text})
                idx += 1
            continue
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                se = text.rfind('. ', max(start + size // 2, end - 200), end)
                if se > start + size // 2:
                    end = se + 1
                else:
                    we = text.rfind(' ', start, end)
                    if we > start:
                        end = we
            piece = text[start:end].strip()
            if piece:
                chunks.append({"id": f"c{idx}", "page": page, "text": piece})
                idx += 1
            start = end - overlap
            if start <= 0:
                start = end
    return chunks


def get_embedding(text: str, client: openai.OpenAI) -> List[float]:
    """Get OpenAI embedding for text."""
    try:
        resp = client.embeddings.create(model="text-embedding-3-small", input=text[:8000])
        return resp.data[0].embedding
    except Exception as e:
        st.error(f"Embedding error: {e}")
        return []


def cosine_sim(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two vectors."""
    a_np = np.array(a)
    b_np = np.array(b)
    return float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np)))


def search_chunks(query: str, chunks: List[Dict], client: openai.OpenAI, top_k: int = 5) -> List[Dict]:
    """Find top-k similar chunks using OpenAI embeddings + cosine similarity."""
    if not chunks:
        return []
    q_emb = get_embedding(query, client)
    if not q_emb:
        return []

    scored = []
    for ch in chunks:
        if "embedding" not in ch or not ch["embedding"]:
            continue
        score = cosine_sim(q_emb, ch["embedding"])
        scored.append({**ch, "score": score})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def chat_rag(query: str, results: List[Dict], history: List[Dict], client: openai.OpenAI) -> Tuple[str, List[Dict], int]:
    """Generate RAG response with citations."""
    ctx_parts = []
    citations = []
    for i, r in enumerate(results):
        ctx_parts.append(f"[Source {i+1}] Page {r['page']}: {r['text']}")
        citations.append({
            "index": i + 1, "page": r["page"], "doc": r.get("doc_name", ""),
            "text": r["text"][:200] + "..." if len(r["text"]) > 200 else r["text"],
            "score": round(r["score"], 3)
        })

    ctx = "\n\n".join(ctx_parts)
    msgs = [
        {"role": "system", "content": f"""You are an expert AI research assistant. Answer based ONLY on the provided context.
ALWAYS cite sources using [Source N] format inline.
If the answer isn't in the context, say "I cannot find this information."
Use markdown formatting. Highlight key terms in **bold**.

Context:
{ctx}"""}
    ]
    for h in history[-6:]:
        msgs.append({"role": h["role"], "content": h["content"]})
    msgs.append({"role": "user", "content": query})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini", messages=msgs, temperature=0.3, max_tokens=2000
        )
        return resp.choices[0].message.content, citations, resp.usage.total_tokens if resp.usage else 0
    except Exception as e:
        return f"Error: {e}", [], 0


def ai_generate(prompt: str, client: openai.OpenAI, max_tokens: int = 1500) -> str:
    """Generic AI text generation."""
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}],
            temperature=0.3, max_tokens=max_tokens
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0;">
        <div style="width:50px;height:50px;background:linear-gradient(135deg,#E53935,#C62828);
                    border-radius:14px;display:flex;align-items:center;justify-content:center;margin:0 auto 10px;">
            <span style="color:white;font-size:24px;">🤖</span>
        </div>
        <h3 style="margin:0;font-size:1.1rem;">AI PDF Chatbot</h3>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # API Key
    with st.expander("🔑 API Key", expanded=not st.session_state.api_key):
        key = st.text_input("OpenAI API Key", type="password",
                           value=st.session_state.api_key or os.getenv("OPENAI_API_KEY", ""),
                           placeholder="sk-...")
        if key:
            st.session_state.api_key = key
            st.session_state.client = None
            st.success("✅ Key set!")

    st.divider()

    # Upload
    st.markdown("<p style='font-weight:600;color:#333;margin-bottom:0.5rem;'>📤 Upload PDFs</p>", unsafe_allow_html=True)
    files = st.file_uploader("Drop PDFs", type=["pdf"], accept_multiple_files=True,
                             key=f"up_{st.session_state.upload_key}", label_visibility="collapsed")

    if files and not st.session_state.processing:
        st.session_state.processing = True
        prog = st.sidebar.progress(0)
        status = st.sidebar.empty()
        client = get_client()

        for fi, f in enumerate(files):
            prog.progress((fi) / len(files))
            status.text(f"Processing {f.name}...")

            data = f.getvalue()
            did = hashlib.md5(data).hexdigest()[:12]
            if did in st.session_state.docs:
                continue

            pages, total = extract_pdf(data)
            if not pages:
                continue

            chunks = chunk_text(pages)

            # Generate embeddings for chunks
            if client:
                status.text(f"Embedding {f.name}...")
                for ch in chunks:
                    ch["embedding"] = get_embedding(ch["text"], client)
                    ch["doc_name"] = f.name
                    ch["doc_id"] = did

            st.session_state.docs[did] = {
                "id": did, "name": f.name, "pages": total,
                "chunks": len(chunks), "size": len(data),
                "time": datetime.now().isoformat()
            }
            st.session_state.chunks.extend(chunks)
            if did not in st.session_state.selected:
                st.session_state.selected.append(did)

        prog.empty()
        status.empty()
        st.session_state.processing = False
        st.session_state.upload_key += 1
        st.rerun()

    st.divider()

    # Document list
    st.markdown("<p style='font-weight:600;color:#333;margin-bottom:0.5rem;'>📚 Documents</p>", unsafe_allow_html=True)

    if not st.session_state.docs:
        st.info("Upload PDFs to start.")
    else:
        for did, doc in st.session_state.docs.items():
            sel = did in st.session_state.selected
            cls = "doc-card sel" if sel else "doc-card"
            st.markdown(f"""
            <div class="{cls}">
                <div style="display:flex;align-items:center;gap:10px;">
                    <div style="width:36px;height:36px;background:rgba(229,57,53,0.1);border-radius:8px;
                                display:flex;align-items:center;justify-content:center;">
                        <span style="font-size:16px;">📄</span>
                    </div>
                    <div style="flex:1;min-width:0;">
                        <p style="margin:0;font-weight:600;font-size:0.85rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{doc['name']}</p>
                        <p style="margin:0;font-size:0.7rem;color:#888;">{doc['pages']} pages • {doc['chunks']} chunks</p>
                    </div>
                    {'<span style="background:#E53935;color:white;padding:2px 8px;border-radius:10px;font-size:0.65rem;">Selected</span>' if sel else ''}
                </div>
            </div>
            """, unsafe_allow_html=True)

            c1, c2 = st.columns([5, 1])
            with c1:
                if st.button(f"{'✓ ' if sel else ''}{doc['name'][:20]}...", key=f"s_{did}",
                            use_container_width=True, type="primary" if sel else "secondary"):
                    if sel:
                        st.session_state.selected.remove(did)
                    else:
                        st.session_state.selected.append(did)
                    st.rerun()
            with c2:
                if st.button("🗑️", key=f"d_{did}", help="Delete"):
                    del st.session_state.docs[did]
                    if did in st.session_state.selected:
                        st.session_state.selected.remove(did)
                    st.session_state.chunks = [c for c in st.session_state.chunks if c.get("doc_id") != did]
                    st.rerun()

    st.divider()

    # Stats
    if st.session_state.docs:
        total_c = len(st.session_state.chunks)
        c1, c2 = st.columns(2)
        c1.metric("Docs", len(st.session_state.docs))
        c2.metric("Chunks", total_c)

    if st.session_state.docs and st.button("🗑️ Clear All", use_container_width=True, type="secondary"):
        st.session_state.docs = {}
        st.session_state.selected = []
        st.session_state.chunks = []
        st.session_state.history = []
        st.rerun()

# =============================================================================
# MAIN HEADER
# =============================================================================
c1, c2 = st.columns([6, 1])
with c1:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px;">
        <div style="width:40px;height:40px;background:linear-gradient(135deg,#E53935,#C62828);border-radius:12px;
                    display:flex;align-items:center;justify-content:center;">
            <span style="color:white;font-size:20px;">📄</span>
        </div>
        <div>
            <h1 style="margin:0;font-size:1.5rem;font-weight:700;color:#1a1a1a;">AI PDF <span style="color:#E53935;">Chatbot</span></h1>
            <p style="margin:0;font-size:0.75rem;color:#888;">RAG-powered document intelligence</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown("<div style='text-align:right;padding-top:8px;'><span style='background:rgba(229,57,53,0.1);color:#E53935;padding:4px 12px;border-radius:20px;font-size:0.75rem;font-weight:600;'>v1.0</span></div>", unsafe_allow_html=True)

st.divider()

# =============================================================================
# TABS
# =============================================================================
tabs = st.tabs(["💬 Chat", "📝 Summary", "🔍 Compare", "🎴 Flashcards", "📝 Quiz", "📊 Dashboard"])

# ---- CHAT TAB ----
with tabs[0]:
    client = get_client()

    if not client:
        st.info("🔑 Enter your OpenAI API key in the sidebar to start chatting.")
    elif not st.session_state.selected:
        st.info("📄 Select documents from the sidebar to start a conversation.")
    else:
        names = [st.session_state.docs[d]["name"] for d in st.session_state.selected if d in st.session_state.docs]
        st.markdown(f"<div style='background:rgba(229,57,53,0.05);border:1px solid rgba(229,57,53,0.15);border-radius:12px;padding:0.75rem 1rem;margin-bottom:1rem;'><p style='margin:0;font-size:0.8rem;color:#666;'><b>💬 Chatting with:</b> {', '.join(names)}</p></div>", unsafe_allow_html=True)

        # Display messages
        for msg in st.session_state.history:
            if msg["role"] == "user":
                st.markdown(f"""
                <div style="display:flex;justify-content:flex-end;margin-bottom:1rem;">
                    <div class="user-msg"><p style="margin:0;font-size:0.9rem;">{msg['content']}</p></div>
                </div>
                """, unsafe_allow_html=True)
            else:
                cites = ""
                if msg.get("citations"):
                    cites = "<div style='margin-top:0.75rem;padding-top:0.75rem;border-top:1px solid rgba(0,0,0,0.08);'>"
                    cites += "<p style='margin:0 0 0.5rem 0;font-size:0.7rem;font-weight:600;color:#888;'>📚 Sources</p>"
                    for c in msg["citations"][:3]:
                        cites += f"<div style='font-size:0.75rem;color:#666;margin-bottom:0.25rem;padding:0.25rem 0.5rem;background:rgba(229,57,53,0.05);border-radius:6px;'><span style='color:#E53935;font-weight:600;'>[Page {c['page']}]</span> {c['doc']} <span style='color:#aaa;'>({c['score']})</span></div>"
                    cites += "</div>"
                st.markdown(f"""
                <div style="display:flex;justify-content:flex-start;margin-bottom:1rem;">
                    <div class="assistant-msg">
                        <div style="font-size:0.9rem;">{msg['content']}</div>
                        {cites}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Input
        st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns([6, 1])
        with c1:
            inp = st.text_input("Ask", key="chat_inp", placeholder="What would you like to know?", label_visibility="collapsed")
        with c2:
            send = st.button("Send", use_container_width=True, type="primary")

        if (send or (inp and inp != st.session_state.get("last_inp", ""))) and inp.strip():
            st.session_state.last_inp = inp
            st.session_state.history.append({"role": "user", "content": inp})

            # Get relevant chunks for selected docs
            sel_chunks = [c for c in st.session_state.chunks if c.get("doc_id") in st.session_state.selected]

            with st.spinner("Thinking..."):
                results = search_chunks(inp, sel_chunks, client, top_k=5)
                resp, citations, tokens = chat_rag(inp, results, st.session_state.history[:-1], client)

            st.session_state.tokens += tokens
            st.session_state.queries += 1
            st.session_state.history.append({"role": "assistant", "content": resp, "citations": citations})
            st.rerun()

# ---- SUMMARY TAB ----
with tabs[1]:
    client = get_client()
    if not client:
        st.info("🔑 Enter your OpenAI API key.")
    elif not st.session_state.selected:
        st.info("📄 Select documents to summarize.")
    else:
        for did in st.session_state.selected:
            if did not in st.session_state.docs:
                continue
            doc = st.session_state.docs[did]
            with st.expander(f"📄 {doc['name']}", expanded=True):
                if st.button("Generate Summary", key=f"sum_{did}"):
                    chunks = [c for c in st.session_state.chunks if c.get("doc_id") == did]
                    ctx = "\n\n".join([c["text"] for c in chunks[:15]])
                    prompt = f"""Summarize this document. Include main thesis, key points, findings, and action items.

Content:
{ctx}

Summary:"""
                    with st.spinner("Generating..."):
                        summary = ai_generate(prompt, client)
                    st.markdown(f"<div style='background:rgba(255,255,255,0.9);border:1px solid rgba(229,57,53,0.1);border-radius:12px;padding:1.5rem;'>{summary}</div>", unsafe_allow_html=True)

# ---- COMPARE TAB ----
with tabs[2]:
    client = get_client()
    if not client:
        st.info("🔑 Enter your OpenAI API key.")
    elif len(st.session_state.selected) < 2:
        st.info("📄 Select at least 2 documents to compare.")
    else:
        if st.button("🔍 Compare Documents", use_container_width=True, type="primary"):
            parts = []
            for did in st.session_state.selected:
                if did not in st.session_state.docs:
                    continue
                chunks = [c["text"] for c in st.session_state.chunks if c.get("doc_id") == did][:5]
                parts.append(f"Document: {st.session_state.docs[did]['name']}\n" + "\n".join(chunks))
            ctx = "\n\n---\n\n".join(parts)
            prompt = f"""Compare these documents. Identify similarities, differences, contradictions, and synthesis.

{ctx}

Analysis:"""
            with st.spinner("Analyzing..."):
                comp = ai_generate(prompt, client, 2000)
            st.markdown(f"<div style='background:rgba(255,255,255,0.9);border:1px solid rgba(229,57,53,0.1);border-radius:12px;padding:1.5rem;'>{comp}</div>", unsafe_allow_html=True)

# ---- FLASHCARDS TAB ----
with tabs[3]:
    client = get_client()
    if not client:
        st.info("🔑 Enter your OpenAI API key.")
    elif not st.session_state.selected:
        st.info("📄 Select documents for flashcards.")
    else:
        if st.button("🎴 Generate Flashcards", use_container_width=True, type="primary"):
            sel_chunks = [c for c in st.session_state.chunks if c.get("doc_id") in st.session_state.selected]
            ctx = "\n\n".join([c["text"] for c in sel_chunks[:10]])
            prompt = f"""Generate 5-10 study flashcards from this content. Return ONLY a JSON array:
[{{"front":"question","back":"answer"}}]

Content:
{ctx}

JSON:"""
            with st.spinner("Generating..."):
                out = ai_generate(prompt, client)
            try:
                cards = json.loads(out)
                for i, card in enumerate(cards):
                    with st.expander(f"🃏 Card {i+1}: {card.get('front','')[:50]}..."):
                        st.markdown(f"<div style='background:rgba(229,57,53,0.05);border-radius:12px;padding:1rem;margin-bottom:0.5rem;'><b style='color:#E53935;'>Q:</b> {card.get('front','')}</div>", unsafe_allow_html=True)
                        st.markdown(f"<div style='background:rgba(255,255,255,0.9);border-radius:12px;padding:1rem;'><b>A:</b> {card.get('back','')}</div>", unsafe_allow_html=True)
            except:
                st.error("Failed to parse flashcards. Try again.")

# ---- QUIZ TAB ----
with tabs[4]:
    client = get_client()
    if not client:
        st.info("🔑 Enter your OpenAI API key.")
    elif not st.session_state.selected:
        st.info("📄 Select documents for quiz.")
    else:
        if st.button("📝 Generate Quiz", use_container_width=True, type="primary"):
            sel_chunks = [c for c in st.session_state.chunks if c.get("doc_id") in st.session_state.selected]
            ctx = "\n\n".join([c["text"] for c in sel_chunks[:10]])
            prompt = f"""Generate a multiple-choice quiz from this content. Return ONLY JSON:
{{"title":"Quiz Title","questions":[{{"question":"Q?","options":["A) opt1","B) opt2","C) opt3","D) opt4"],"correct_answer":"B","explanation":"Why"}}]}}

Content:
{ctx}

JSON:"""
            with st.spinner("Generating..."):
                out = ai_generate(prompt, client)
            try:
                quiz = json.loads(out)
                st.markdown(f"<h2 style='text-align:center;color:#E53935;'>{quiz.get('title','Quiz')}</h2>", unsafe_allow_html=True)
                for i, q in enumerate(quiz.get("questions", [])):
                    st.markdown(f"<div style='background:rgba(255,255,255,0.9);border:1px solid rgba(229,57,53,0.1);border-radius:16px;padding:1.5rem;margin-bottom:1rem;'><p style='margin:0 0 1rem 0;font-weight:600;'><span style='color:#E53935;'>Q{i+1}.</span> {q.get('question','')}</p></div>", unsafe_allow_html=True)
                    for opt in q.get("options", []):
                        st.markdown(f"<div style='padding:0.5rem 1rem;margin-bottom:0.5rem;background:rgba(0,0,0,0.03);border-radius:8px;'>{opt}</div>", unsafe_allow_html=True)
                    with st.expander("Show Answer"):
                        st.markdown(f"<div style='background:rgba(76,175,80,0.1);border:1px solid rgba(76,175,80,0.3);border-radius:8px;padding:1rem;'><b style='color:#4CAF50;'>✓ Correct: {q.get('correct_answer','')}</b><p style='margin:0.5rem 0 0 0;color:#666;'>{q.get('explanation','')}</p></div>", unsafe_allow_html=True)
            except:
                st.error("Failed to parse quiz. Try again.")

# ---- DASHBOARD TAB ----
with tabs[5]:
    st.markdown("<h2 style='color:#333;margin-bottom:1.5rem;'>📊 Dashboard</h2>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-num">{len(st.session_state.docs)}</div>
            <div class="metric-label">Documents</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-num">{st.session_state.queries}</div>
            <div class="metric-label">Queries</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-num">{st.session_state.tokens:,}</div>
            <div class="metric-label">Tokens Used</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-box">
            <div class="metric-num">{len(st.session_state.chunks)}</div>
            <div class="metric-label">Chunks</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:2rem;'></div>", unsafe_allow_html=True)

    if st.session_state.docs:
        st.markdown("<h3 style='color:#333;margin-bottom:1rem;'>📁 Documents</h3>", unsafe_allow_html=True)
        data = []
        for d in st.session_state.docs.values():
            data.append({
                "Name": d["name"], "Pages": d["pages"], "Chunks": d["chunks"],
                "Size": f"{d['size']/1024:.1f} KB",
                "Uploaded": datetime.fromisoformat(d["time"]).strftime("%b %d, %Y %H:%M")
            })
        st.dataframe(data, use_container_width=True, hide_index=True)

    if st.session_state.history:
        st.markdown("<h3 style='color:#333;margin:1.5rem 0 1rem;'>💬 Recent Chat</h3>", unsafe_allow_html=True)
        for msg in st.session_state.history[-10:]:
            if msg["role"] == "user":
                st.markdown(f"<p style='margin:0;color:#E53935;font-weight:500;'>👤 {msg['content'][:100]}...</p>", unsafe_allow_html=True)
            else:
                st.markdown(f"<p style='margin:0 0 0.5rem 0;color:#666;'>🤖 {msg['content'][:150]}...</p>", unsafe_allow_html=True)
