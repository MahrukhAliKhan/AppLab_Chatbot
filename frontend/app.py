import os
from typing import List

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="AppLab PDF Chatbot", page_icon="🤖", layout="wide")
st.title("AppLab PDF Chatbot")
st.caption("Upload PDFs and ask questions powered by a simple RAG pipeline.")


def upload_document(file) -> dict | None:
    files = {"file": (file.name, file.getvalue(), file.type)}
    try:
        resp = requests.post(f"{BACKEND_URL}/upload", files=files, timeout=120)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Upload failed: {exc}")
        return None


def ask_question(question: str) -> dict | None:
    try:
        resp = requests.post(
            f"{BACKEND_URL}/chat", json={"question": question}, timeout=60
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Chat request failed: {exc}")
        return None


with st.sidebar:
    st.header("1) Upload a PDF")
    pdf_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if st.button("Upload", type="primary") and pdf_file:
        result = upload_document(pdf_file)
        if result:
            st.success(
                f"Uploaded `{result['doc_id']}` with {result['chunks_added']} chunks."
            )


st.header("2) Ask a question")
question = st.text_input("Enter your question", placeholder="What does the document say about ...?")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Thinking..."):
            response = ask_question(question)
        if response:
            st.subheader("Answer")
            st.write(response.get("answer", "No answer generated."))

            sources: List[str] = response.get("sources") or []
            if sources:
                st.subheader("Sources")
                for i, chunk in enumerate(sources, start=1):
                    st.markdown(f"**Chunk {i}:** {chunk}")
