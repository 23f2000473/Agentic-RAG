import streamlit as st
from embeddings import retriever
from main import ask_question

st.set_page_config(
    page_title="Milvus RAG Assistant",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Milvus RAG Assistant")
st.caption("Semantic search powered by Milvus + LangChain")

# Input box
query = st.text_input(
    "Ask a question about your documents:",
    placeholder="What is this document about?"
)

if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching Milvus..."):
            result = ask_question(query)

        st.subheader("📌 Answer")
        st.write(result["answer"])

