import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.models import ChatRequest, ChatResponse, UploadResponse
from app.rag import RAGPipeline
from app.utils import chunk_text, extract_text_from_pdf, normalize_whitespace

DATA_DIR = Path("data")
UPLOAD_DIR = DATA_DIR / "uploads"

app = FastAPI(title="AppLab PDF Chatbot", version="0.1.0")
rag_pipeline: RAGPipeline | None = None

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _load_pipeline() -> None:
    global rag_pipeline
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    rag_pipeline = RAGPipeline(data_dir=DATA_DIR)


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    if rag_pipeline is None:
        raise HTTPException(status_code=500, detail="RAG pipeline not initialized.")

    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="File is empty.")

    doc_id = os.path.splitext(file.filename or "document")[0]
    saved_path = UPLOAD_DIR / f"{doc_id}.pdf"
    saved_path.write_bytes(payload)

    try:
        raw_text = extract_text_from_pdf(payload)
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=400, detail=f"Failed to read PDF: {exc}") from exc

    cleaned_text = normalize_whitespace(raw_text)
    chunks = chunk_text(cleaned_text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text found in the PDF.")

    chunks_added = rag_pipeline.add_document(chunks, doc_id=doc_id)
    return UploadResponse(
        message="Upload processed and indexed.",
        chunks_added=chunks_added,
        doc_id=doc_id,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    if rag_pipeline is None:
        raise HTTPException(status_code=500, detail="RAG pipeline not initialized.")
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer, sources = rag_pipeline.query(request.question)
    return ChatResponse(answer=answer, sources=sources)


@app.get("/healthz")
async def healthcheck() -> dict:
    return {"status": "ok"}
