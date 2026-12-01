"""
standalone.py  --  QuickRAG Dense
=================================
APPROACH 1: Dense-vector RAG with LLM query refinement.

  Ingest : file -> LangChain loader -> recursive chunks (1000 chars / 150 overlap)
           -> SentenceTransformer embeddings -> ChromaDB
  Query  : raw question -> Groq LLM rewrites it (query refinement)
           -> ChromaDB cosine/semantic top-k -> Groq LLM answers from the chunks
"""
import os
import shutil
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from loguru import logger
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()

# --- Configuration (all overridable from .env) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "dense_collection")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DATA_DIR = Path("./data")

# --- Prompts ---
SYSTEM_PROMPT = (
    "You are a precise, pragmatic assistant. You refine user queries to maximize retrieval "
    "quality, maintain factual grounding, and respond with clear, concise explanations "
    "based strictly on provided context. If context is insufficient, state limitations."
)
DEVELOPER_PROMPT = (
    "First, refine the user's raw query to better target the corpus. Then answer using only "
    "the retrieved chunks. Prefer technical clarity, cite chunk IDs inline where relevant, "
    "and avoid speculation."
)
REFINE_TEMPLATE = (
    "Refine the following query to maximize retrieval quality from a technical corpus.\n\n"
    "Raw Query:\n{query}\n\n"
    "Output only the refined query, no commentary."
)
ANSWER_TEMPLATE = (
    "System:\n{system}\nDeveloper:\n{dev}\n\n"
    "User Query: {query}\nRefined Query: {refined}\n\n"
    "Context Chunks (id: content):\n{context}\n\n"
    "Task: Provide a direct, well-structured answer grounded strictly in the context. "
    "Prefer concise, technical clarity. If uncertain or insufficient context, say so."
)

app = FastAPI(title="QuickRAG Dense", version="2.0.0")


# --- Data models ---
class QueryRequest(BaseModel):
    query: str
    top_k: int = 3
    min_score: float = 0.0


class ChunkResult(BaseModel):
    chunk_id: str
    score: float
    content: str
    metadata: Dict[str, Any]


class QueryResponse(BaseModel):
    refined_query: str
    top_chunks: List[ChunkResult]
    answer: str


class UploadResponse(BaseModel):
    filename: str
    status: str
    chunks_added: int


# --- Core logic ---
_vectorstore = None  # cached so the embedding model loads only once


def get_llm():
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing in environment variables.")
    return ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL)


def get_vectorstore():
    """Open (or create) the ChromaDB collection; cached after the first call."""
    global _vectorstore
    if _vectorstore is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        _vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION,
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
        )
    return _vectorstore


def process_file(file_path: Path) -> int:
    """Load -> chunk -> embed -> store. Returns the number of chunks added."""
    logger.info(f"Processing file: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        docs = PyPDFLoader(str(file_path)).load()
    elif suffix in [".txt", ".md", ".log"]:
        docs = TextLoader(str(file_path), encoding="utf-8").load()
    else:
        logger.warning(f"Unsupported file type: {file_path}")
        return 0
    if not docs:
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata = c.metadata or {}
        c.metadata["chunk_id"] = f"{file_path.name}-chunk-{i}"
        c.metadata["source"] = str(file_path)

    vs = get_vectorstore()
    vs.add_texts(
        texts=[c.page_content for c in chunks],
        metadatas=[c.metadata for c in chunks],
        ids=[c.metadata["chunk_id"] for c in chunks],
    )
    logger.info(f"Stored {len(chunks)} chunks from {file_path.name}")
    return len(chunks)


def refine_query(llm: ChatGroq, raw_query: str) -> str:
    refined = llm.invoke(REFINE_TEMPLATE.format(query=raw_query)).content.strip()
    logger.info(f"Refined query: {refined}")
    return refined


def retrieve_chunks(vs: Chroma, query: str, top_k: int) -> List[Dict[str, Any]]:
    """Dense semantic search: embed the query, return the top_k nearest chunks."""
    results = vs.similarity_search_with_relevance_scores(query, k=top_k)
    return [
        {
            "chunk_id": doc.metadata.get("chunk_id", "unknown"),
            "score": float(score),
            "content": doc.page_content,
            "metadata": doc.metadata,
        }
        for doc, score in results
    ]


def answer_with_context(llm, user_query: str, refined_query: str, chunks) -> str:
    context_str = "\n---\n".join(f"{c['chunk_id']}: {c['content']}" for c in chunks)
    prompt = ANSWER_TEMPLATE.format(
        system=SYSTEM_PROMPT, dev=DEVELOPER_PROMPT,
        query=user_query, refined=refined_query, context=context_str,
    )
    return llm.invoke(prompt).content.strip()


# --- Endpoints ---
@app.on_event("startup")
async def startup_event():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Server ready. Data dir: {DATA_DIR.absolute()}")


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Save an uploaded PDF/text file to ./data and ingest it into ChromaDB."""
    try:
        safe_name = Path(file.filename).name  # blocks path traversal
        file_path = DATA_DIR / safe_name
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        count = process_file(file_path)
        return UploadResponse(
            filename=safe_name,
            status=f"Ingested {safe_name}: {count} chunks added.",
            chunks_added=count,
        )
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(payload: QueryRequest):
    """Refine the query, retrieve dense top-k chunks, generate a grounded answer."""
    try:
        llm = get_llm()
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    vs = get_vectorstore()

    refined = refine_query(llm, payload.query)
    chunks = retrieve_chunks(vs, refined, payload.top_k)
    if payload.min_score > 0:
        chunks = [c for c in chunks if c["score"] >= payload.min_score]
    if not chunks:
        return QueryResponse(refined_query=refined, top_chunks=[],
                             answer="No relevant chunks found. Upload documents first.")

    answer = answer_with_context(llm, payload.query, refined, chunks)
    return QueryResponse(
        refined_query=refined,
        top_chunks=[ChunkResult(**c) for c in chunks],
        answer=answer,
    )


@app.delete("/reset")
def reset():
    """Delete the whole collection (handy for demos)."""
    global _vectorstore
    get_vectorstore().delete_collection()
    _vectorstore = None
    return {"status": "collection deleted"}


@app.get("/health")
def health():
    return {"status": "ok", "approach": "dense", "collection": CHROMA_COLLECTION}
