"""Civil Construction Project Management RAG API (Groq + FastAPI).

Run locally:   uvicorn main:app --reload
Open docs:     http://127.0.0.1:8000/docs
"""
import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()  # loads backend/.env locally; on Railway variables come from the dashboard

from rag import RAGStore  # noqa: E402  (imported after load_dotenv on purpose)
from schemas import (  # noqa: E402
    AddDocumentRequest,
    AddDocumentResponse,
    AskRequest,
    AskResponse,
    DocumentInfo,
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("civil-rag-api")

store = RAGStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load starter Civil Construction SOP documents from backend/data/ on startup."""
    try:
        n = store.load_folder("data")
        log.info("Loaded %d chunks from data/", n)
    except Exception as e:
        log.error("Could not load starter documents: %s", e)
    yield


app = FastAPI(
    title="Civil Construction PM RAG API",
    description=(
        "Ask questions about civil construction SOPs: concrete & rebar QA/QC, "
        "site HSE safety, FIDIC/PEC contracts & IPCs, scheduling/RFIs, and handover closeout. "
        "Built with FastAPI, NumPy TF-IDF cosine search, and Groq API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS allows a frontend hosted on Vercel or Netlify to call this API on Railway.
origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Civil Construction Project Management RAG API (Groq) is running. Visit /docs to try it."
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_provider": "groq",
        "model": os.getenv("CHAT_MODEL", "openai/gpt-oss-120b"),
        "documents": len(store.list_documents()),
        "chunks": len(store.chunks),
        "api_key_set": bool(os.getenv("GROQ_API_KEY", "").strip()),
    }


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return store.list_documents()


@app.post("/documents", response_model=AddDocumentResponse, status_code=201)
def add_document(doc: AddDocumentRequest):
    title = doc.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Document title cannot be blank.")
    try:
        added = store.add_document(title, doc.text)
    except Exception as e:
        log.error("Indexing failed: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Could not index the document. Check the server logs.",
        )
    if added == 0:
        raise HTTPException(status_code=400, detail="Document text has no words to index.")
    return AddDocumentResponse(title=title, chunks_added=added, total_chunks=len(store.chunks))


@app.post("/upload", response_model=AddDocumentResponse, status_code=201)
async def upload_file(file: UploadFile = File(...)):
    name = Path(file.filename or "upload").name
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in {"txt", "md", "pdf"}:
        raise HTTPException(status_code=400, detail="Only .txt, .md and .pdf files are allowed.")
    raw = await file.read()
    if len(raw) > 2_000_000:
        raise HTTPException(status_code=413, detail="File is larger than 2 MB.")
    if ext == "pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as e:
            log.warning("Invalid PDF upload '%s': %s", name, e)
            raise HTTPException(status_code=400, detail="Could not read the uploaded PDF file.")
    else:
        text = raw.decode("utf-8", errors="ignore")
    if len(text.strip()) < 20:
        raise HTTPException(status_code=400, detail="The file has no readable text (min 20 chars).")
    title = Path(name).stem.strip() or "upload"
    try:
        added = store.add_document(title, text)
    except Exception as e:
        log.error("Indexing failed: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Could not index the uploaded file. Check the server logs.",
        )
    return AddDocumentResponse(title=title, chunks_added=added, total_chunks=len(store.chunks))


@app.delete("/documents/{title}")
def delete_document(title: str):
    if not store.remove_document(title):
        raise HTTPException(status_code=404, detail=f"No document called '{title}'.")
    return {"deleted": title, "total_chunks": len(store.chunks)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        answer, sources = store.answer(req.question, req.top_k)
    except Exception as e:
        log.error("Answering failed: %s", e)
        raise HTTPException(
            status_code=502,
            detail="Groq API did not respond. Check the server logs and GROQ_API_KEY.",
        )
    return AskResponse(question=req.question, answer=answer, sources=sources)
