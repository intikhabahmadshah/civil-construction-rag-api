"""Pydantic models defining request and response shapes for the Civil Construction RAG API.

FastAPI uses these models to validate incoming JSON, filter outgoing JSON,
and auto-generate the interactive Swagger documentation at /docs.
"""
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        examples=["What is the minimum wet curing duration for OPC concrete?"],
    )
    top_k: int = Field(
        3,
        ge=1,
        le=10,
        description="Number of most relevant document chunks to retrieve",
    )


class Source(BaseModel):
    title: str
    text: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]


class AddDocumentRequest(BaseModel):
    title: str = Field(
        ...,
        min_length=1,
        max_length=100,
        examples=["concrete-curing-addendum"],
    )
    text: str = Field(
        ...,
        min_length=20,
        examples=[
            "Mass concrete pours exceeding 1.5 m depth require embedded thermocouples "
            "and a maximum core-to-surface temperature differential of 20 degrees Celsius."
        ],
    )


class AddDocumentResponse(BaseModel):
    title: str
    chunks_added: int
    total_chunks: int


class DocumentInfo(BaseModel):
    title: str
    chunks: int
