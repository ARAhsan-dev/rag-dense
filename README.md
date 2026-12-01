# QuickRAG Dense: Dense-Vector RAG with Query Refinement

RAG approach 1. Semantic retrieval over a ChromaDB vector index, with an LLM that rewrites the user's question before searching.

## Approach
| Stage | What happens |
|---|---|
| Document processing | PDF / `.txt` / `.md` / `.log` loaded with LangChain loaders |
| Chunking | `RecursiveCharacterTextSplitter`, 1000 characters, 150 overlap |
| Indexing | `all-MiniLM-L6-v2` embeddings stored in ChromaDB |
| Retrieval | LLM refines the query, then dense top-k similarity search |
| Generation | Groq (`llama-3.3-70b-versatile`) answers strictly from the retrieved chunks and cites chunk IDs |

**Strength:** understands paraphrases and meaning. **Weakness:** can miss exact keywords, codes and rare terms (solved by the Hybrid repo).

## Document collection
`sample_docs/` holds 7 short articles on NLP/RAG topics. You can also upload your own PDFs or text files through `/upload`.

## Setup (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then add your GROQ_API_KEY (free at https://console.groq.com/keys)
```
Or just double-click `start.bat`. See `COMMANDS.txt` for details.

## Run
```powershell
python demo.py                                              # prints every stage for 3 sample questions
uvicorn standalone:app --reload --host 0.0.0.0 --port 8000  # API at http://localhost:8000/docs
```
The demo's retrieval stages work without a key; refinement and the final answer need `GROQ_API_KEY`.

## API
| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | health check |
| POST | `/upload` | ingest a document |
| POST | `/query` | `{ "query": "...", "top_k": 3 }` returns refined query, chunks, answer |
| DELETE | `/reset` | clear the index |

## Dependencies
FastAPI, Uvicorn, LangChain (+ community, text-splitters, chroma, huggingface, groq), ChromaDB, sentence-transformers, pypdf, python-dotenv, loguru. See `requirements.txt`.

## Files
`standalone.py` (backend) · `demo.py` (stage-by-stage demo) · `index.html` (explainer slides) · `sample_docs/` · `start.bat` · `COMMANDS.txt` · `.env.example`
