# AppLab PDF Chatbot

Python RAG chatbot that lets you upload PDF documents, builds embeddings with Hugging Face models, stores them in a FAISS vector store, and answers questions through a FastAPI backend with a Streamlit UI.

## Features
- FastAPI backend with `/upload` and `/chat` endpoints.
- PDF text extraction, chunking, and embedding via `sentence-transformers/all-MiniLM-L6-v2`.
- Retrieval + generation using a lightweight `flan-t5-small` text2text model.
- Streamlit front-end for uploads and chat.
- Dockerized runtime exposing backend on `8000` and UI on `8501`.

## Quickstart (local)
```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# run backend
uvicorn app.main:app --reload --port 8000

# in another shell, run frontend
streamlit run frontend/app.py --server.port 8501
```

## API
- `POST /upload` (multipart file `file`): Upload a PDF, extracts text, chunks, embeds, and stores in FAISS. Returns `doc_id` and chunk count.
- `POST /chat` (`{"question": "..."}`): Retrieves top chunks and generates an answer plus source snippets.
- `GET /healthz`: Basic health check.

## Docker
```bash
docker build -t applab-chatbot .
docker run -p 8000:8000 -p 8501:8501 applab-chatbot
```
Backend will be on `http://localhost:8000`, Streamlit on `http://localhost:8501`.

## Front-end usage
1) Upload a PDF from the sidebar.  
2) Ask a question in the main panel.  
3) Answers show with retrieved source chunks.

## Architecture
- **Extraction**: `pdfplumber` -> plain text -> whitespace normalization.
- **Chunking**: Overlapping word chunks (size 500, overlap 50) to improve recall.
- **Embedding**: SentenceTransformer (`all-MiniLM-L6-v2`).
- **Store**: FAISS `IndexFlatL2` persisted to `data/index.faiss` with metadata in `data/chunks.json`.
- **Generation**: Hugging Face `flan-t5-small` text2text pipeline conditioned on retrieved context.

## Notes
- Models download on first run; ensure internet or pre-cache as needed.
- Data and index files live under `data/`. Remove them to reset the knowledge base.
- Adjust chunk sizes or model names in `app/rag.py` if you want different trade-offs.
