import hashlib
import os
import tempfile

import streamlit as st

from rag_langchain_new import (
    load_pdf,
    build_vector_store,
    ask_rag,
    clear_history,
)

st.set_page_config(
    page_title="Medical AI Assistant",
    page_icon="🩺",
)

st.title("🩺 Medical AI Assistant")
st.caption(
    "Educational prototype only — answers strictly from the uploaded PDF and is not a medical diagnosis."
)

# ---------------- SESSION STATE ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False

if "loaded_file_sig" not in st.session_state:
    st.session_state.loaded_file_sig = None

# ---------------- CLEAR CHAT ----------------
if st.button("🗑️ Clear Chat"):
    st.session_state.messages = []
    clear_history()
    st.rerun()

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "📄 Upload Medical PDF",
    type=["pdf"],
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_sig = (uploaded_file.name, hashlib.sha256(file_bytes).hexdigest())

    if st.session_state.loaded_file_sig != file_sig:
        pdf_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                pdf_path = tmp.name

            with st.spinner("Reading PDF and building search index..."):
                text = load_pdf(pdf_path)
                if not text.strip():
                    st.error(
                        "No readable text was found in this PDF. Please upload a text-based PDF."
                    )
                    st.session_state.pdf_loaded = False
                else:
                    build_vector_store(text, uploaded_file.name)
                    st.session_state.pdf_loaded = True
                    st.session_state.loaded_file_sig = file_sig
                    st.success(f"✅ PDF Loaded Successfully: {uploaded_file.name}")
        except Exception as exc:
            st.session_state.pdf_loaded = False
            st.error(f"Could not process PDF: {exc}")
        finally:
            if pdf_path and os.path.exists(pdf_path):
                os.unlink(pdf_path)
    elif st.session_state.pdf_loaded:
        st.caption(f"Loaded document: **{uploaded_file.name}**")

# ---------------- CHAT HISTORY ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---------------- USER INPUT ----------------
query = st.chat_input("Ask your medical question...")

if query:
    if not query.strip():
        st.warning("⚠️ Please enter a valid question.")
        st.stop()

    if not st.session_state.pdf_loaded:
        st.warning("⚠️ Please upload a PDF first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.write(query)

    with st.spinner("Generating answer..."):
        try:
            answer = ask_rag(query)
        except Exception as exc:
            answer = f"Sorry, could not generate an answer right now: {exc}"

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.write(answer)
