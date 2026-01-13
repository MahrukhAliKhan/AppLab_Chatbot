from typing import List

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    message: str = Field(..., description="Status message for the upload")
    chunks_added: int = Field(..., description="Number of text chunks stored")
    doc_id: str = Field(..., description="Identifier derived from the uploaded file name")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User question for the chatbot")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="Model-generated response")
    sources: List[str] = Field(
        default_factory=list,
        description="Chunks of text retrieved from the uploaded documents",
    )
