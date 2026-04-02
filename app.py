import streamlit as st
import tempfile
import os
from ingest import build_index
from rag_chain import load_chain

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="centered"
)

st.title("PDF Chatbot")
st.caption("Powered by HuggingFace Embeddings + Groq Llama 3 (100% Free)")

st.divider()

# --- Upload Section ---
uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type="pdf",
    help="Upload any PDF — textbook, report, manual, etc."
)

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(uploaded_file.read())
        tmp_path = f.name

    with st.spinner("Reading and indexing your PDF... (first time may take 1-2 min to download embedding model)"):
        build_index(tmp_path)
        os.unlink(tmp_path)

    st.success("PDF indexed successfully! Ask your questions below.")
    st.divider()

    # --- Chat Section ---
    query = st.text_input(
        "Ask a question about your document:",
        placeholder="e.g. What is the main topic of this document?"
    )

    if query:
        with st.spinner("Thinking..."):
            chain = load_chain()
            result = chain.invoke({"query": query})

        st.markdown("### Answer")
        st.write(result["result"])

        st.divider()
        with st.expander("View retrieved source chunks"):
            for i, doc in enumerate(result["source_documents"]):
                page = doc.metadata.get("page", "?")
                st.markdown(f"**Chunk {i+1} — Page {page}**")
                st.write(doc.page_content[:400] + "...")
                st.divider()

else:
    st.info("Please upload a PDF file to get started.")