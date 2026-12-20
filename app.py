import os
import hashlib
from typing import List, Dict, Any

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ----------------------------- Page setup ------------------------------------
st.set_page_config(
    page_title="DocuMind RAG | Chat with PDFs",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling ---------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
      :root { --ink:#eaf0ff; --muted:#aab7d4; --panel:#111a31; --line:rgba(174,192,255,.15); }
      html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
      .stApp {
        background:
          radial-gradient(ellipse at 12% 4%, rgba(97,75,255,.22), transparent 34%),
          radial-gradient(ellipse at 90% 18%, rgba(0,208,190,.14), transparent 30%),
          linear-gradient(135deg,#080d1b 0%,#0b1224 55%,#10162b 100%);
        color:var(--ink);
      }
      [data-testid="stHeader"] { background:rgba(8,13,27,.55); }
      [data-testid="stSidebar"] { background:linear-gradient(180deg,#101a33,#0b1224); border-right:1px solid var(--line); }
      [data-testid="stSidebar"] * { color:#eaf0ff; }
      .hero {
        padding:1.55rem 1.7rem; border:1px solid rgba(160,174,255,.22);
        border-radius:24px; background:linear-gradient(120deg,rgba(98,78,255,.2),rgba(0,205,190,.08));
        box-shadow:0 18px 60px rgba(0,0,0,.22); margin-bottom:1.25rem;
        animation: rise .65s ease both;
      }
      .hero h1 { font-family:'Space Grotesk',sans-serif; font-size:clamp(2rem,4vw,3.2rem); line-height:1.08; margin:0; color:#fff; }
      .hero p { color:#c0cbed; margin:.65rem 0 0; font-size:1.02rem; }
      .gradient-text { background:linear-gradient(90deg,#9c8cff,#5eead4); -webkit-background-clip:text; background-clip:text; color:transparent; }
      .stat {
        border:1px solid var(--line); border-radius:18px; padding:1rem 1.1rem;
        background:rgba(19,29,54,.78); min-height:100px; animation: rise .7s ease both;
      }
      .stat .num { font:700 1.65rem 'Space Grotesk'; color:#fff; }
      .stat .lbl { color:#aebcda; font-size:.85rem; }
      .section-title { font:600 1.15rem 'Space Grotesk'; color:#f4f6ff; margin:.7rem 0; }
      .stButton>button {
        border:0; border-radius:12px; font-weight:700; color:#071326;
        background:linear-gradient(100deg,#a99bff,#5eead4); padding:.62rem 1.05rem;
        transition:transform .2s ease,filter .2s ease; box-shadow:0 8px 24px rgba(76,220,211,.12);
      }
      .stButton>button:hover { transform:translateY(-2px); filter:brightness(1.08); }
      .stTextInput input, .stTextArea textarea, .stSelectbox div[data-baseweb="select"] {
        background:#111b33 !important; border-color:rgba(174,192,255,.22) !important; border-radius:12px !important;
      }
      [data-testid="stFileUploader"] section { background:rgba(17,27,51,.72); border:1px dashed rgba(151,165,255,.45); border-radius:16px; }
      .pill { display:inline-block; border:1px solid rgba(94,234,212,.35); color:#7ff5e2; border-radius:999px; padding:.25rem .65rem; font-size:.78rem; margin-right:.35rem; }
      .hint { color:#9eaccb; font-size:.86rem; }
      @keyframes rise { from {opacity:0; transform:translateY(12px)} to {opacity:1;transform:translateY(0)} }
      @media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Constants -------------------------------------
DEFAULT_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 850
DEFAULT_OVERLAP = 140


# ----------------------------- Helpers ---------------------------------------
@st.cache_resource(show_spinner="Loading local embedding model…")
def load_embedder(model_name: str):
    """Loads a public Sentence Transformers model locally for embeddings."""
    return SentenceTransformer(model_name)


def extract_pdf_text(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    reader = PdfReader(__import__("io").BytesIO(pdf_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": page_number, "text": text})
    return pages


def split_into_chunks(pages: List[Dict[str, Any]], chunk_size: int, overlap: int):
    """Character-based chunking with word boundaries; each chunk keeps page metadata."""
    chunks = []
    for item in pages:
        words = item["text"].split()
        current, current_len = [], 0
        for word in words:
            extra = len(word) + (1 if current else 0)
            if current and current_len + extra > chunk_size:
                chunks.append({"text": " ".join(current), "page": item["page"]})
                # retain an approximate overlap in words
                keep, used = [], 0
                for old_word in reversed(current):
                    if used + len(old_word) + 1 > overlap:
                        break
                    keep.insert(0, old_word)
                    used += len(old_word) + 1
                current = keep
                current_len = len(" ".join(current))
            current.append(word)
            current_len += len(word) + (1 if len(current) > 1 else 0)
        if current:
            chunks.append({"text": " ".join(current), "page": item["page"]})
    return chunks


def build_faiss_index(chunks, embedder):
    texts = [c["text"] for c in chunks]
    vectors = embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])  # cosine similarity for normalized vectors
    index.add(vectors)
    return index, vectors


def retrieve(question: str, index, chunks, embedder, top_k: int):
    query_vector = embedder.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, ids = index.search(query_vector, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            results.append({**chunks[int(idx)], "score": float(score)})
    return results


def answer_with_groq(question: str, context: List[Dict[str, Any]], api_key: str, model: str):
    client = Groq(api_key=api_key)
    context_text = "\n\n".join(
        f"[Page {item['page']} | similarity {item['score']:.3f}]\n{item['text']}"
        for item in context
    )
    system_prompt = (
        "You are a careful document question-answering assistant. Answer using only "
        "the supplied document context. If the answer is not in the context, say you "
        "could not find it in the uploaded document. Do not invent facts. Cite page "
        "numbers in square brackets, for example [Page 3]."
    )
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"DOCUMENT CONTEXT:\n{context_text}\n\nQUESTION:\n{question}"},
        ],
    )
    return response.choices[0].message.content or "The model returned an empty response."


def clear_document():
    for key in ("chunks", "faiss_index", "doc_name", "doc_hash", "page_count"):
        st.session_state.pop(key, None)


# ----------------------------- Sidebar ---------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Workspace settings")
    st.caption("Connect your Groq account and tune retrieval.")
    configured_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    configured_key = configured_key or os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API key",
        value=configured_key,
        type="password",
        placeholder="gsk_…",
        help="Your key is used for this session only. Do not commit it to GitHub.",
    )
    model_name = st.text_input(
        "Groq model name",
        value=DEFAULT_MODEL,
        help="Enter a model ID currently available to your Groq account.",
    )
    st.markdown("---")
    st.markdown("### Retrieval settings")
    top_k = st.slider("Relevant chunks to retrieve", 1, 8, 4)
    chunk_size = st.slider("Chunk size (characters)", 400, 1600, DEFAULT_CHUNK_SIZE, 50)
    overlap = st.slider("Chunk overlap (characters)", 0, 300, DEFAULT_OVERLAP, 10)
    st.markdown("---")
    st.markdown("### Embeddings")
    st.markdown(f"<span class='pill'>Open-source</span><span class='pill'>Runs locally</span>", unsafe_allow_html=True)
    st.caption(f"`{EMBEDDING_MODEL}`")
    st.caption("FAISS index and embeddings are held in app memory; re-upload after a restart.")
    if st.button("🧹 Clear uploaded document", use_container_width=True):
        clear_document()
        st.rerun()

# ----------------------------- Main UI ---------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="pill">RAG • PDF intelligence • Open-source embeddings</div>
      <h1>Meet <span class="gradient-text">DocuMind</span></h1>
      <p>Upload a PDF, ask questions, and get grounded answers with page references.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown("<div class='stat'><div class='num'>01 · Upload</div><div class='lbl'>Bring your PDF into the workspace</div></div>", unsafe_allow_html=True)
with col_b:
    st.markdown("<div class='stat'><div class='num'>02 · Retrieve</div><div class='lbl'>Find the most relevant document chunks</div></div>", unsafe_allow_html=True)
with col_c:
    st.markdown("<div class='stat'><div class='num'>03 · Ask</div><div class='lbl'>Get answers grounded in your document</div></div>", unsafe_allow_html=True)

st.markdown("<div class='section-title'>📄 Your document</div>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("Choose a PDF document", type=["pdf"], help="Text-based PDFs work best. Scanned PDFs need OCR, which is not included in this starter app.")

if uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    if st.session_state.get("doc_hash") != digest:
        clear_document()
        try:
            with st.spinner("Reading PDF and preparing document chunks…"):
                pages = extract_pdf_text(pdf_bytes)
                if not pages:
                    st.error("No selectable text was found. This may be a scanned PDF; add OCR support to process it.")
                    st.stop()
                chunks = split_into_chunks(pages, chunk_size, overlap)
                if not chunks:
                    st.error("No usable text chunks were created from this PDF.")
                    st.stop()
                embedder = load_embedder(EMBEDDING_MODEL)
                index, _ = build_faiss_index(chunks, embedder)
                st.session_state["chunks"] = chunks
                st.session_state["faiss_index"] = index
                st.session_state["doc_name"] = uploaded_file.name
                st.session_state["doc_hash"] = digest
                st.session_state["page_count"] = len(pages)
            st.success(f"Indexed **{uploaded_file.name}** — {len(pages)} text pages and {len(chunks)} chunks.")
        except Exception as exc:
            st.error(f"Could not process this PDF: {exc}")
            st.stop()

if st.session_state.get("chunks"):
    st.markdown(
        f"<span class='pill'>📎 {st.session_state['doc_name']}</span>"
        f"<span class='pill'>{st.session_state['page_count']} pages</span>"
        f"<span class='pill'>{len(st.session_state['chunks'])} chunks indexed</span>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='section-title'>💬 Ask your document</div>", unsafe_allow_html=True)
    question = st.text_area(
        "Your question",
        placeholder="Example: Summarize the key findings and mention the pages where they appear…",
        height=100,
        label_visibility="collapsed",
    )
    ask_col, info_col = st.columns([1, 2])
    with ask_col:
        ask_clicked = st.button("✨ Generate answer", type="primary", use_container_width=True)
    with info_col:
        st.markdown("<p class='hint'>Answers are generated from retrieved passages. Always verify important details against the source PDF.</p>", unsafe_allow_html=True)

    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a question first.")
        elif not api_key.strip():
            st.warning("Add your Groq API key in the sidebar, or configure GROQ_API_KEY in Streamlit secrets.")
        elif not model_name.strip():
            st.warning("Enter a Groq model name in the sidebar.")
        else:
            try:
                embedder = load_embedder(EMBEDDING_MODEL)
                with st.spinner("Searching your document and generating an answer…"):
                    retrieved = retrieve(
                        question.strip(), st.session_state["faiss_index"],
                        st.session_state["chunks"], embedder, top_k
                    )
                    answer = answer_with_groq(question.strip(), retrieved, api_key.strip(), model_name.strip())
                st.markdown("### 🧠 Answer")
                st.markdown(answer)
                with st.expander("🔎 Retrieved source passages"):
                    for i, item in enumerate(retrieved, start=1):
                        st.markdown(f"**Source {i} · Page {item['page']} · Similarity {item['score']:.3f}**")
                        st.write(item["text"])
                        if i != len(retrieved):
                            st.divider()
            except Exception as exc:
                st.error(f"Request failed: {exc}")
                st.info("Check that the API key is valid, the model ID is available to your account, and your Groq quota/rate limit has not been reached.")
else:
    st.info("Upload a PDF above to build your searchable knowledge base.")

st.markdown("---")
st.markdown(
    "<p class='hint'>Built with Streamlit · Sentence Transformers · FAISS · Groq. "
    "PDF content and vectors are processed in the running app; this starter does not persist documents between restarts.</p>",
    unsafe_allow_html=True,
)
