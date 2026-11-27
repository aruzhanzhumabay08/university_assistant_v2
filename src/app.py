import streamlit as st
from src.rag_pipeline import answer_question
from src.vector_database import get_collection_stats
from src.config import TOP_K, SCORE_THRESHOLD, EMBEDDING_MODEL, LLM_PROVIDER

st.set_page_config(page_title="University RAG Assistant", page_icon="🎓", layout="wide")

st.title("🎓 University Knowledge Base RAG Assistant")
st.caption("Ask questions about academic policies, courses, exams, scholarships, dormitories, and campus services.")

# Sidebar: system status and retrieval controls
with st.sidebar:
    st.header("System Status")
    try:
        stats = get_collection_stats()
        if stats["exists"]:
            st.success(f"Qdrant Connected · {stats['points_count']} chunks indexed")
        else:
            st.warning("Qdrant connected, but collection is empty. Run ingestion script.")
        categories = ["All"] + stats["categories"]
    except Exception as exc:
        st.error(f"Qdrant Offline: {exc}")
        categories = ["All"]

    st.divider()
    st.header("Retrieval Settings")
    selected_category = st.selectbox("Filter by Category", options=categories, index=0)
    top_k = st.slider("Top-K Passages", min_value=1, max_value=10, value=TOP_K)
    score_threshold = st.slider(
        "Min Similarity Score", min_value=0.0, max_value=0.9, value=SCORE_THRESHOLD, step=0.05
    )
    st.caption(f"Provider: `{LLM_PROVIDER}` | Embeddings: `{EMBEDDING_MODEL}`")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"View {len(msg['sources'])} Retrieved Sources"):
                for i, src in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"**{i}. {src.get('title', 'Document')}** — *{src.get('section', 'N/A')}* "
                        f"(score: `{src.get('score', 0):.3f}`)"
                    )
                    st.caption(f"File: `{src.get('source', 'unknown')}` | Category: `{src.get('category', 'General')}`")
                    st.write(src.get("text", ""))
                    st.divider()

# Chat input
if prompt := st.chat_input("e.g., What is the minimum GPA to keep a scholarship?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching university documents and generating answer..."):
            try:
                result = answer_question(
                    question=prompt.strip(),
                    top_k=top_k,
                    category=selected_category,
                    score_threshold=score_threshold,
                )
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander(f"View {len(result['sources'])} Retrieved Sources"):
                        for i, src in enumerate(result["sources"], start=1):
                            st.markdown(
                                f"**{i}. {src.get('title', 'Document')}** — *{src.get('section', 'N/A')}* "
                                f"(score: `{src.get('score', 0):.3f}`)"
                            )
                            st.caption(f"File: `{src.get('source', 'unknown')}` | Category: `{src.get('category', 'General')}`")
                            st.write(src.get("text", ""))
                            st.divider()
                st.session_state.messages.append(
                    {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
                )
            except Exception as exc:
                st.error(f"Error: {exc}")
                st.info("Verify that Qdrant is running (`docker compose up -d`), documents are ingested, and `.env` is configured.")
