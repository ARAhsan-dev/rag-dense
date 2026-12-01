"""Command-line demo of every stage (no server needed).
Retrieval works without a key; refinement + answer need GROQ_API_KEY in .env."""
from pathlib import Path
import standalone as rag

QUESTIONS = [
    "What problem does RAG solve?",
    "Why use overlap when chunking documents?",
    "How is cosine similarity related to inner product?",
]

print("=== STAGE 1-3: process, chunk, embed, index ===")
for f in sorted(Path("sample_docs").glob("*.txt")):
    n = rag.process_file(f)
    print(f"  {f.name}: {n} chunk(s) stored in ChromaDB")

vs = rag.get_vectorstore()
llm = rag.get_llm() if rag.GROQ_API_KEY else None
for q in QUESTIONS:
    print(f"\n=== QUESTION: {q}")
    refined = rag.refine_query(llm, q) if llm else q
    print(f"[refined query] {refined}")
    chunks = rag.retrieve_chunks(vs, refined, 3)
    print("[retrieved chunks]")
    for c in chunks:
        print(f"   ({c['score']:.3f}) {c['chunk_id']}: {c['content'][:80]}...")
    if llm:
        print("[answer]", rag.answer_with_context(llm, q, refined, chunks))
    else:
        print("[answer] skipped (set GROQ_API_KEY in .env)")
