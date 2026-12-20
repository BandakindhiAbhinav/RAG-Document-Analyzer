import os
import streamlit as st
from datetime import datetime
import chromadb
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.core.prompts import PromptTemplate

from ingest import ingest_documents
from document_manager import get_all_status, set_status, get_active_files, scan_data_folder

load_dotenv()

# ==========================================
# UI Configuration & Styling
# ==========================================
st.set_page_config(page_title="Claims Intelligence Copilot", page_icon="🏦", layout="wide")

st.markdown("""
<style>
    /* Main Background & Text */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Headers */
    h1, h2, h3, h4 {
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    
    /* Expander Styling */
    .streamlit-expanderHeader {
        background-color: #1e293b !important;
        border-radius: 8px !important;
        color: #94a3b8 !important;
    }
    .streamlit-expanderContent {
        background-color: #0f172a !important;
        border: 1px solid #334155 !important;
        border-top: none !important;
        border-radius: 0 0 8px 8px !important;
    }
    
    /* Chat bubbles */
    [data-testid="stChatMessage"] {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #334155;
    }
    
    /* Confidence Badges */
    .badge-high {
        background-color: #059669;
        color: white;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .badge-medium {
        background-color: #d97706;
        color: white;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .badge-review {
        background-color: #dc2626;
        color: white;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    /* Document card styles in sidebar */
    .doc-card {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 12px;
        margin-bottom: 8px;
        border-radius: 8px;
        background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
        border: 1px solid rgba(255,255,255,0.03);
    }
    .doc-card:hover { box-shadow: 0 6px 18px rgba(2,6,23,0.6); }
    .doc-left { display:block; max-width:70%; }
    .doc-left .doc-meta { color: #94a3b8; font-size: 0.85rem; margin-top:4px; }
    .doc-right { text-align: right; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# Initialize Global Settings
# ==========================================
@st.cache_resource
def setup_llama_index(_groq_api_key):
    # Set global embedding model
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Set global LLM
    Settings.llm = Groq(model="llama-3.1-8b-instant", api_key=_groq_api_key)

@st.cache_resource
def get_query_engine():
    db = chromadb.PersistentClient(path=".chroma_db")
    chroma_collection = db.get_or_create_collection("policies", metadata={"hnsw:space": "cosine"})
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    
    index = VectorStoreIndex.from_vector_store(
        vector_store,
        embed_model=Settings.embed_model,
    )
    
    # Custom QA Prompt for Adjusters
    qa_prompt_tmpl_str = (
        "You are an expert Claims Intelligence Copilot assisting insurance adjusters.\n"
        "Context information is below.\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Given the context information and no prior knowledge, answer the query.\n"
        "Analyze coverage, exclusions, and claim eligibility strictly based on the provided text.\n"
        "If the answer is not contained in the context, explicitly state 'I cannot determine this from the provided documents.'\n"
        "Query: {query_str}\n"
        "Answer: "
    )
    qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)
    
    query_engine = index.as_query_engine(
        similarity_top_k=5,
        text_qa_template=qa_prompt_tmpl
    )
    return query_engine

    
# ==========================================
# Sidebar: Documents Explorer (compact)
# ==========================================
with st.sidebar:
    st.title("⚙️ Configuration")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        api_key = st.text_input("Enter Groq API Key:", type="password")
    else:
        st.success("Groq API Key detected in environment.")

    st.markdown("---")

    # Documents explorer (collapsible)
    # Initialize doc status in session
    os.makedirs("data", exist_ok=True)
    if "doc_status" not in st.session_state:
        st.session_state.doc_status = get_all_status()

    def _handle_toggle(filename: str):
        key = f"doc_chk__{filename}"
        val = st.session_state.get(key, False)
        set_status(filename, val)
        st.session_state.doc_status[filename] = val

    def _select_all():
        for fn in list(st.session_state.doc_status.keys()):
            set_status(fn, True)
            st.session_state.doc_status[fn] = True

    def _clear_all():
        for fn in list(st.session_state.doc_status.keys()):
            set_status(fn, False)
            st.session_state.doc_status[fn] = False

    def _refresh():
        from document_manager import ensure_defaults
        ensure_defaults()
        st.session_state.doc_status = get_all_status()

    # Collapsible documents section
    with st.expander(f"📂 Documents", expanded=True):
        # Top row: title with counts and action buttons
        total_docs = len(st.session_state.doc_status)
        included = sum(1 for v in st.session_state.doc_status.values() if v)
        cols = st.columns([0.6, 0.13, 0.13, 0.14])
        with cols[0]:
            st.markdown(f"**Documents ({included}/{total_docs} selected)**")
        with cols[1]:
            if st.button("✓", help="Select all documents", key="_select_all_btn"):
                _select_all()
        with cols[2]:
            if st.button("✗", help="Clear all selections", key="_clear_all_btn"):
                _clear_all()
        with cols[3]:
            if st.button("🔄", help="Refresh document list", key="_refresh_btn"):
                _refresh()

        # Search box
        search_q = st.text_input("🔍 Search documents...", key="doc_search")

        # Document list: compact, scrollable
        st.markdown("<div style='max-height:300px;overflow:auto;padding-right:6px;'>", unsafe_allow_html=True)
        any_files = False
        for fn, enabled in sorted(st.session_state.doc_status.items()):
            if search_q and search_q.strip().lower() not in fn.lower():
                continue
            any_files = True
            chk_key = f"doc_chk__{fn}"
            if chk_key not in st.session_state:
                st.session_state[chk_key] = bool(enabled)
            # compact checkbox with filename
            st.checkbox(fn, value=st.session_state[chk_key], key=chk_key, on_change=_handle_toggle, args=(fn,))
        if not any_files:
            st.markdown("No PDF files found. Upload a document to begin.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    # Upload area remains unchanged
    uploaded_files = st.file_uploader("Upload Policy PDFs", type=["pdf"], accept_multiple_files=True)

    if st.button("Process & Index Documents"):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Saving and embedding documents..."):
                os.makedirs("data", exist_ok=True)
                for file in uploaded_files:
                    with open(os.path.join("data", file.name), "wb") as f:
                        f.write(file.getbuffer())

                from document_manager import ensure_defaults
                ensure_defaults()
                st.session_state.doc_status = get_all_status()

                success = ingest_documents()
                if success:
                    st.success("Documents successfully ingested!")
                    get_query_engine.clear()
                else:
                    st.error("Failed to ingest documents.")

# ==========================================
# Main Chat Interface
# ==========================================
st.title("🏦 Claims Intelligence Copilot")
st.markdown("Ask natural language questions about coverage, exclusions, and claim eligibility based on the uploaded policy documents.")

if not api_key:
    st.info("Please provide a Groq API Key in the sidebar to start chatting.")
    st.stop()

# Initialize models
setup_llama_index(api_key)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "confidence" in msg and msg["confidence"]:
            conf_class = "badge-high" if msg["confidence"] == "HIGH" else "badge-medium" if msg["confidence"] == "MEDIUM" else "badge-review"
            st.markdown(f'<span class="{conf_class}">Confidence: {msg["confidence"]}</span>', unsafe_allow_html=True)
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Source Citations"):
                for source in msg["sources"]:
                    st.markdown(f"- **File:** {source['file']} (Page {source['page']})")
                    st.markdown(f"  > *\"{source['text']}...\"*")

# Chat input
# Determine whether at least one document is included in search
if "doc_status" not in st.session_state:
    st.session_state.doc_status = get_all_status()
included = sum(1 for v in st.session_state.doc_status.values() if v)
total_docs = len(st.session_state.doc_status)
has_active = included > 0

if not has_active:
    st.markdown(
        "<div style='padding:12px;border-radius:8px;background:#fff3cd;color:#664d03;border:1px solid #ffeeba;'>⚠ <strong>No documents selected.</strong><br>Please select at least one document to enable question answering.</div>",
        unsafe_allow_html=True,
    )

prompt = st.chat_input("Ask about coverage, e.g., 'Does this policy cover water damage?'", disabled=not has_active)
if prompt:
    # Add user message to state and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Analyzing policies..."):
            try:
                engine = get_query_engine()

                # Run the query
                response = engine.query(prompt)

                # Post-filter retrieved nodes to include only those from active files
                active_files = get_active_files()
                source_nodes = response.source_nodes or []
                filtered_nodes = []
                for node in source_nodes:
                    metadata = node.metadata or {}
                    fname = metadata.get("source") or metadata.get("file_name") or metadata.get("document")
                    if not fname:
                        continue
                    base = os.path.basename(str(fname))
                    if base in active_files or str(fname) in active_files:
                        filtered_nodes.append(node)

                # Build source list and determine confidence from filtered nodes
                sources = []
                max_score = 0.0
                for node in filtered_nodes:
                    score = node.score if node.score is not None else 0.0
                    max_score = max(max_score, score)

                    metadata = node.metadata or {}
                    file_name = metadata.get("source") or metadata.get("file_name") or metadata.get("document") or "Unknown Document"
                    file_name = os.path.basename(str(file_name))
                    page_label = metadata.get("page_label", "Unknown Page")
                    text_snippet = node.text[:150].replace("\n", " ")

                    sources.append({
                        "file": file_name,
                        "page": page_label,
                        "text": text_snippet,
                        "score": float(score)
                    })

                # Determine confidence based on cosine similarity
                if max_score > 0.75:
                    confidence = "HIGH"
                    conf_class = "badge-high"
                elif max_score > 0.5:
                    confidence = "MEDIUM"
                    conf_class = "badge-medium"
                else:
                    confidence = "REVIEW REQUIRED"
                    conf_class = "badge-review"

                # If filtering removed all candidates, show professional message (no exception)
                if len(sources) == 0:
                    response_text = "No relevant content found in the selected documents. Try enabling additional documents in the Search Scope." 
                    st.markdown(response_text)
                    st.markdown(f'<span class="{conf_class}">Confidence: {confidence}</span>', unsafe_allow_html=True)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response_text,
                        "confidence": confidence,
                        "sources": []
                    })
                    # don't present the LLM's original response which may include inactive docs
                else:
                    # Display response from LLM and filtered sources
                    st.markdown(response.response)
                    st.markdown(f'<span class="{conf_class}">Confidence: {confidence}</span>', unsafe_allow_html=True)
                    if sources:
                        with st.expander("📚 Source Citations"):
                            for source in sources:
                                st.markdown(f"- **File:** {source['file']} (Page {source['page']})")
                                st.markdown(f"  > *\"{source['text']}...\"*")

                    # Save to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response.response,
                        "confidence": confidence,
                        "sources": sources
                    })

            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
