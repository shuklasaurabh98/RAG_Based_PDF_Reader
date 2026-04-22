# """
# RAG Engine - Core logic for PDF ingestion, chunking, embedding, and retrieval
# Uses Google Gemini API (new google-genai SDK)
# """

# import fitz  # PyMuPDF
# import numpy as np
# import re
# from typing import Optional
# from google import genai
# from google.genai import types


# # ─── Configuration ────────────────────────────────────────────────────────────

# EMBED_MODEL   = "models/text-embedding-004"   # Gemini embedding model
# CHAT_MODEL    = "gemini-2.0-flash"     # Gemini chat model
# CHUNK_SIZE    = 600    # characters per chunk
# CHUNK_OVERLAP = 100    # overlap between consecutive chunks
# TOP_K         = 5      # number of chunks to retrieve
# MIN_SCORE     = 0.4    # cosine-similarity threshold


# # ─── PDF Parsing ──────────────────────────────────────────────────────────────

# def extract_text_from_pdf(pdf_bytes: bytes) -> str:
#     """Extract all text from a PDF given its raw bytes."""
#     doc = fitz.open(stream=pdf_bytes, filetype="pdf")
#     pages = []
#     for page_num, page in enumerate(doc):
#         text = page.get_text("text")
#         if text.strip():
#             pages.append(f"[Page {page_num + 1}]\n{text.strip()}")
#     doc.close()
#     return "\n\n".join(pages)


# def get_pdf_metadata(pdf_bytes: bytes) -> dict:
#     """Extract basic PDF metadata."""
#     doc = fitz.open(stream=pdf_bytes, filetype="pdf")
#     meta = doc.metadata or {}
#     page_count = doc.page_count
#     doc.close()
#     return {
#         "title":  meta.get("title", "Unknown"),
#         "author": meta.get("author", "Unknown"),
#         "pages":  page_count,
#     }


# # ─── Chunking ─────────────────────────────────────────────────────────────────

# def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
#     """Split text into overlapping chunks, preserving page hints."""
#     page_pattern = re.compile(r"\[Page (\d+)\]")
#     segments = page_pattern.split(text)

#     chunks = []
#     chunk_id = 0
#     buffer = ""
#     current_page = 1

#     for seg in segments:
#         if seg.isdigit():
#             current_page = int(seg)
#             continue
#         buffer += " " + seg.strip()

#         while len(buffer) >= chunk_size:
#             chunk_slice = buffer[:chunk_size].strip()
#             if chunk_slice:
#                 chunks.append({
#                     "chunk_id":  chunk_id,
#                     "text":      chunk_slice,
#                     "page_hint": current_page,
#                 })
#                 chunk_id += 1
#             buffer = buffer[chunk_size - overlap:]

#     if buffer.strip():
#         chunks.append({
#             "chunk_id":  chunk_id,
#             "text":      buffer.strip(),
#             "page_hint": current_page,
#         })

#     return chunks


# # ─── Embedding (new google-genai SDK) ────────────────────────────────────────

# def embed_texts(client, texts: list) -> list:
#     """Embed a list of strings using Gemini text-embedding-004."""
#     embeddings = []
#     for t in texts:
#         result = client.models.embed_content(
#             model=EMBED_MODEL,
#             contents=t,
#             config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
#         )
#         embeddings.append(result.embeddings[0].values)
#     return embeddings


# def embed_query(client, query: str) -> list:
#     """Embed a single query string."""
#     result = client.models.embed_content(
#         model=EMBED_MODEL,
#         contents=query,
#         config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
#     )
#     return result.embeddings[0].values


# # ─── Vector Store (in-memory, cosine similarity) ─────────────────────────────

# class VectorStore:
#     def __init__(self):
#         self.chunks = []
#         self.matrix: Optional[np.ndarray] = None

#     def build(self, chunks: list, embeddings: list):
#         self.chunks = chunks
#         self.matrix = np.array(embeddings, dtype=np.float32)
#         norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
#         norms = np.where(norms == 0, 1e-10, norms)
#         self.matrix = self.matrix / norms

#     def search(self, query_vec: list, top_k: int = TOP_K) -> list:
#         if self.matrix is None or len(self.chunks) == 0:
#             return []
#         q = np.array(query_vec, dtype=np.float32)
#         q_norm = q / (np.linalg.norm(q) + 1e-10)
#         scores = self.matrix @ q_norm
#         top_indices = np.argsort(scores)[::-1][:top_k]
#         results = []
#         for idx in top_indices:
#             score = float(scores[idx])
#             if score >= MIN_SCORE:
#                 results.append({**self.chunks[idx], "score": round(score, 4)})
#         return results

#     def is_ready(self) -> bool:
#         return self.matrix is not None and len(self.chunks) > 0

#     def stats(self) -> dict:
#         return {
#             "total_chunks": len(self.chunks),
#             "vector_dim":   int(self.matrix.shape[1]) if self.matrix is not None else 0,
#         }


# # ─── RAG Agent ────────────────────────────────────────────────────────────────

# SYSTEM_PROMPT = """You are a precise document Q&A assistant.
# Your ONLY source of knowledge is the context chunks retrieved from the uploaded PDF.

# Rules:
# 1. Answer ONLY from the provided context. Do NOT use outside knowledge.
# 2. If the answer is not found in the context, say exactly: "I couldn't find relevant information in the uploaded PDF for this question."
# 3. Always cite the page number(s) when possible (e.g., "According to page 3...").
# 4. Be concise, factual, and structured.
# 5. If the question is completely unrelated to the document, politely decline.
# """


# class RAGAgent:
#     """Full RAG pipeline: PDF → chunk → embed → store → retrieve → answer."""

#     def __init__(self, api_key: str):
#         self.client   = genai.Client(api_key=api_key)
#         self.store    = VectorStore()
#         self.pdf_meta = {}
#         self.history  = []

#     def ingest_pdf(self, pdf_bytes: bytes, progress_callback=None) -> dict:
#         def log(msg):
#             if progress_callback:
#                 progress_callback(msg)

#         log("Extracting text from PDF…")
#         self.pdf_meta = get_pdf_metadata(pdf_bytes)
#         raw_text = extract_text_from_pdf(pdf_bytes)

#         if not raw_text.strip():
#             raise ValueError("No extractable text found. The PDF may be scanned/image-only.")

#         log(f"Chunking text ({len(raw_text):,} chars)…")
#         chunks = chunk_text(raw_text)

#         log(f"Embedding {len(chunks)} chunks via Gemini…")
#         texts = [c["text"] for c in chunks]
#         embeddings = embed_texts(self.client, texts)

#         log("Building vector index…")
#         self.store.build(chunks, embeddings)
#         self.history = []

#         stats = {**self.pdf_meta, **self.store.stats(), "char_count": len(raw_text)}
#         log("Ready ✓")
#         return stats

#     def query(self, question: str) -> dict:
#         if not self.store.is_ready():
#             return {"answer": "Please upload a PDF first.", "sources": [], "retrieved_chunks": []}

#         q_vec = embed_query(self.client, question)
#         hits  = self.store.search(q_vec, top_k=TOP_K)

#         if not hits:
#             return {
#                 "answer":           "I couldn't find relevant information in the uploaded PDF for this question.",
#                 "sources":          [],
#                 "retrieved_chunks": [],
#             }

#         context_parts = [
#             f"[Chunk {h['chunk_id']} | Page ~{h['page_hint']} | Score {h['score']}]\n{h['text']}"
#             for h in hits
#         ]
#         context_block = "\n\n---\n\n".join(context_parts)

#         history_text = "\n".join(
#             f"{m['role'].upper()}: {m['content']}" for m in self.history[-6:]
#         )

#         prompt = (
#             f"{SYSTEM_PROMPT}\n\n"
#             f"=== RETRIEVED CONTEXT ===\n{context_block}\n\n"
#             f"=== CONVERSATION HISTORY ===\n{history_text}\n\n"
#             f"=== QUESTION ===\n{question}\n\n"
#             f"=== ANSWER (from context only) ==="
#         )

#         response = self.client.models.generate_content(
#             model=CHAT_MODEL,
#             contents=prompt,
#         )
#         answer = response.text.strip()

#         self.history.append({"role": "user",      "content": question})
#         self.history.append({"role": "assistant", "content": answer})

#         return {
#             "answer":           answer,
#             "sources":          [{"page": h["page_hint"], "score": h["score"]} for h in hits],
#             "retrieved_chunks": hits,
#         }

#     def reset(self):
#         self.store    = VectorStore()
#         self.pdf_meta = {}
#         self.history  = []



# """
# RAG Engine - Core logic for PDF ingestion, chunking, embedding, and retrieval
# Uses Google Gemini API (new google-genai SDK)
# """

# import fitz  # PyMuPDF
# import numpy as np
# import re
# from typing import Optional
# from google import genai
# from google.genai import types
# import time


# # ─── Configuration ────────────────────────────────────────────────────────────

# EMBED_MODEL   = "gemini-embedding-001"  # ✅ Fixed: correct model name for new SDK
# CHAT_MODEL    = "gemini-2.5-flash-lite"
# CHUNK_SIZE    = 1200
# CHUNK_OVERLAP = 200
# TOP_K         = 8
# MIN_SCORE     = 0.4


# # ─── PDF Parsing ──────────────────────────────────────────────────────────────

# def extract_text_from_pdf(pdf_bytes: bytes) -> str:
#     doc = fitz.open(stream=pdf_bytes, filetype="pdf")
#     pages = []
#     for page_num, page in enumerate(doc):
#         text = page.get_text("text")
#         if text.strip():
#             pages.append(f"[Page {page_num + 1}]\n{text.strip()}")
#     doc.close()
#     return "\n\n".join(pages)


# def get_pdf_metadata(pdf_bytes: bytes) -> dict:
#     doc = fitz.open(stream=pdf_bytes, filetype="pdf")
#     meta = doc.metadata or {}
#     page_count = doc.page_count
#     doc.close()
#     return {
#         "title":  meta.get("title", "Unknown"),
#         "author": meta.get("author", "Unknown"),
#         "pages":  page_count,
#     }


# # ─── Chunking ─────────────────────────────────────────────────────────────────

# def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
#     page_pattern = re.compile(r"\[Page (\d+)\]")
#     segments = page_pattern.split(text)

#     chunks = []
#     chunk_id = 0
#     buffer = ""
#     current_page = 1

#     for seg in segments:
#         if seg.isdigit():
#             current_page = int(seg)
#             continue
#         buffer += " " + seg.strip()

#         while len(buffer) >= chunk_size:
#             chunk_slice = buffer[:chunk_size].strip()
#             if chunk_slice:
#                 chunks.append({
#                     "chunk_id":  chunk_id,
#                     "text":      chunk_slice,
#                     "page_hint": current_page,
#                 })
#                 chunk_id += 1
#             buffer = buffer[chunk_size - overlap:]

#     if buffer.strip():
#         chunks.append({
#             "chunk_id":  chunk_id,
#             "text":      buffer.strip(),
#             "page_hint": current_page,
#         })

#     return chunks


# # ─── Embedding ────────────────────────────────────────────────────────────────

# # def embed_texts(client, texts: list) -> list:
# #     """✅ Fixed: embed all texts in a single batched API call."""
# #     result = client.models.embed_content(
# #         model=EMBED_MODEL,
# #         contents=texts,
# #         config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
# #     )
# #     return [e.values for e in result.embeddings]


# def embed_texts(client, texts: list) -> list:
#     """Embed texts in batches of 100 with rate-limit handling."""
#     BATCH_SIZE = 100
#     all_embeddings = []

#     for i in range(0, len(texts), BATCH_SIZE):
#         batch = texts[i:i + BATCH_SIZE]
        
#         # Retry loop for rate limit errors
#         while True:
#             try:
#                 result = client.models.embed_content(
#                     model=EMBED_MODEL,
#                     contents=batch,
#                     config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
#                 )
#                 all_embeddings.extend([e.values for e in result.embeddings])
#                 break  # success, move to next batch

#             except Exception as e:
#                 err = str(e)
#                 if "429" in err or "RESOURCE_EXHAUSTED" in err:
#                     # Extract retry delay from error if possible
#                     wait = 60
#                     import re
#                     match = re.search(r"retry.*?(\d+)s", err, re.IGNORECASE)
#                     if match:
#                         wait = int(match.group(1)) + 5  # add 5s buffer
#                     print(f"Rate limited. Waiting {wait}s before retrying...")
#                     time.sleep(wait)
#                 else:
#                     raise  # re-raise non-rate-limit errors

#         # Small delay between batches to avoid hitting rate limit again
#         if i + BATCH_SIZE < len(texts):
#             time.sleep(62)  # free tier resets every 60s

#     return all_embeddings


# def embed_query(client, query: str) -> list:
#     result = client.models.embed_content(
#         model=EMBED_MODEL,
#         contents=query,
#         config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
#     )
#     return result.embeddings[0].values


# # ─── Vector Store ─────────────────────────────────────────────────────────────

# class VectorStore:
#     def __init__(self):
#         self.chunks = []
#         self.matrix: Optional[np.ndarray] = None

#     def build(self, chunks: list, embeddings: list):
#         self.chunks = chunks
#         self.matrix = np.array(embeddings, dtype=np.float32)
#         norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
#         norms = np.where(norms == 0, 1e-10, norms)
#         self.matrix = self.matrix / norms

#     def search(self, query_vec: list, top_k: int = TOP_K) -> list:
#         if self.matrix is None or len(self.chunks) == 0:
#             return []
#         q = np.array(query_vec, dtype=np.float32)
#         q_norm = q / (np.linalg.norm(q) + 1e-10)
#         scores = self.matrix @ q_norm
#         top_indices = np.argsort(scores)[::-1][:top_k]
#         results = []
#         for idx in top_indices:
#             score = float(scores[idx])
#             if score >= MIN_SCORE:
#                 results.append({**self.chunks[idx], "score": round(score, 4)})
#         return results

#     def is_ready(self) -> bool:
#         return self.matrix is not None and len(self.chunks) > 0

#     def stats(self) -> dict:
#         return {
#             "total_chunks": len(self.chunks),
#             "vector_dim":   int(self.matrix.shape[1]) if self.matrix is not None else 0,
#         }


# # ─── RAG Agent ────────────────────────────────────────────────────────────────

# SYSTEM_PROMPT = """You are a precise document Q&A assistant.
# Your ONLY source of knowledge is the context chunks retrieved from the uploaded PDF.

# Rules:
# 1. Answer ONLY from the provided context. Do NOT use outside knowledge.
# 2. If the answer is not found in the context, say exactly: "I couldn't find relevant information in the uploaded PDF for this question."
# 3. Always cite the page number(s) when possible (e.g., "According to page 3...").
# 4. Be concise, factual, and structured.
# 5. If the question is completely unrelated to the document, politely decline.
# """


# class RAGAgent:
#     def __init__(self, api_key: str):
#         self.client   = genai.Client(api_key=api_key)
#         self.store    = VectorStore()
#         self.pdf_meta = {}
#         self.history  = []

#     def ingest_pdf(self, pdf_bytes: bytes, progress_callback=None) -> dict:
#         def log(msg):
#             if progress_callback:
#                 progress_callback(msg)

#         log("Extracting text from PDF…")
#         self.pdf_meta = get_pdf_metadata(pdf_bytes)
#         raw_text = extract_text_from_pdf(pdf_bytes)

#         if not raw_text.strip():
#             raise ValueError("No extractable text found. The PDF may be scanned/image-only.")

#         log(f"Chunking text ({len(raw_text):,} chars)…")
#         chunks = chunk_text(raw_text)

#         log(f"Embedding {len(chunks)} chunks via Gemini (batched)…")
#         texts = [c["text"] for c in chunks]
#         embeddings = embed_texts(self.client, texts)

#         log("Building vector index…")
#         self.store.build(chunks, embeddings)
#         self.history = []

#         stats = {**self.pdf_meta, **self.store.stats(), "char_count": len(raw_text)}
#         log("Ready ✓")
#         return stats

#     def query(self, question: str) -> dict:
#         if not self.store.is_ready():
#             return {"answer": "Please upload a PDF first.", "sources": [], "retrieved_chunks": []}

#         q_vec = embed_query(self.client, question)
#         hits  = self.store.search(q_vec, top_k=TOP_K)

#         if not hits:
#             return {
#                 "answer":           "I couldn't find relevant information in the uploaded PDF for this question.",
#                 "sources":          [],
#                 "retrieved_chunks": [],
#             }

#         context_parts = [
#             f"[Chunk {h['chunk_id']} | Page ~{h['page_hint']} | Score {h['score']}]\n{h['text']}"
#             for h in hits
#         ]
#         context_block = "\n\n---\n\n".join(context_parts)

#         history_text = "\n".join(
#             f"{m['role'].upper()}: {m['content']}" for m in self.history[-6:]
#         )

#         prompt = (
#             f"{SYSTEM_PROMPT}\n\n"
#             f"=== RETRIEVED CONTEXT ===\n{context_block}\n\n"
#             f"=== CONVERSATION HISTORY ===\n{history_text}\n\n"
#             f"=== QUESTION ===\n{question}\n\n"
#             f"=== ANSWER (from context only) ==="
#         )

#         response = self.client.models.generate_content(
#             model=CHAT_MODEL,
#             contents=prompt,
#         )
#         answer = response.text.strip()

#         self.history.append({"role": "user",      "content": question})
#         self.history.append({"role": "assistant", "content": answer})

#         return {
#             "answer":           answer,
#             "sources":          [{"page": h["page_hint"], "score": h["score"]} for h in hits],
#             "retrieved_chunks": hits,
#         }

#     def reset(self):
#         self.store    = VectorStore()
#         self.pdf_meta = {}
#         self.history  = []


"""
RAG Engine - Core logic for PDF ingestion, chunking, embedding, and retrieval
Uses Google Gemini API (new google-genai SDK)
"""

import fitz  # PyMuPDF
import numpy as np
import re
from typing import Optional
from google import genai
from google.genai import types
import time
import random

# ─── Configuration ────────────────────────────────────────────────────────────

EMBED_MODEL   = "gemini-embedding-001"  # Gemini embedding model
CHAT_MODEL    = "gemini-3.1-flash-lite-preview"      # Gemini chat model

CHUNK_SIZE    = 1200   # ↑ larger chunks = more context per chunk
CHUNK_OVERLAP = 200    # ↑ more overlap = no content lost at boundaries
TOP_K         = 8      # ↑ retrieve more chunks for richer answers
MIN_SCORE     = 0.35   # ↓ slightly lower threshold to catch more relevant content


# ─── PDF Parsing ──────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Extract all text from a PDF given its raw bytes."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        if text.strip():
            pages.append(f"[Page {page_num + 1}]\n{text.strip()}")
    doc.close()
    return "\n\n".join(pages)


def get_pdf_metadata(pdf_bytes: bytes) -> dict:
    """Extract basic PDF metadata."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    meta = doc.metadata or {}
    page_count = doc.page_count
    doc.close()
    return {
        "title":  meta.get("title", "Unknown"),
        "author": meta.get("author", "Unknown"),
        "pages":  page_count,
    }


# ─── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    """
    Split text into overlapping chunks, preserving page hints.
    Tries to split on sentence/paragraph boundaries when possible.
    """
    page_pattern = re.compile(r"\[Page (\d+)\]")
    segments = page_pattern.split(text)

    chunks = []
    chunk_id = 0
    buffer = ""
    current_page = 1

    for seg in segments:
        if seg.isdigit():
            current_page = int(seg)
            continue
        buffer += " " + seg.strip()

        while len(buffer) >= chunk_size:
            # Try to break at a sentence boundary (. ! ?) within the last 200 chars
            split_at = chunk_size
            boundary = re.search(r'[.!?\n]\s', buffer[chunk_size - 200: chunk_size])
            if boundary:
                split_at = chunk_size - 200 + boundary.end()

            chunk_slice = buffer[:split_at].strip()
            if chunk_slice:
                chunks.append({
                    "chunk_id":  chunk_id,
                    "text":      chunk_slice,
                    "page_hint": current_page,
                })
                chunk_id += 1
            buffer = buffer[split_at - overlap:]

    if buffer.strip():
        chunks.append({
            "chunk_id":  chunk_id,
            "text":      buffer.strip(),
            "page_hint": current_page,
        })

    return chunks


# ─── Embedding ────────────────────────────────────────────────────────────────

# def embed_texts(client, texts: list) -> list:
#     """
#     Embed a list of strings using Gemini embedding model in batches.
#     This prevents 429 Rate Limit errors.
#     """
#     embeddings = []
#     # Gemini can handle up to 100 texts in a single batch request
#     batch_size = 90 
    
#     for i in range(0, len(texts), batch_size):
#         batch = texts[i : i + batch_size]
#         try:
#             result = client.models.embed_content(
#                 model=EMBED_MODEL,
#                 contents=batch, # Pass the whole list here
#                 config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
#             )
#             # Extract the values from each embedding in the result
#             for emb in result.embeddings:
#                 embeddings.append(emb.values)
#         except Exception as e:
#             # If a batch fails, wait a moment and consider reducing batch_size
#             raise e
            
#     return embeddings

def embed_texts(client, texts: list) -> list:
    embeddings = []
    # Smaller batches prevent "Token Per Minute" exhaustion
    batch_size = 15 
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        
        # Mandatory 4-second pause to prevent "Burst" 429s
        if i > 0:
            time.sleep(4) 
            
        try:
            result = client.models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config={"task_type": "RETRIEVAL_DOCUMENT"},
            )
            embeddings.extend([emb.values for emb in result.embeddings])
        except Exception as e:
            if "429" in str(e):
                print("Hit quota limit. Waiting 60 seconds...")
                time.sleep(60) # Longer wait if we hit the wall
                # Optional: add logic to retry the current batch here
            else:
                raise e
                
    return embeddings


def embed_query(client, query: str) -> list:
    """Embed a single query string."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return result.embeddings[0].values


# ─── Vector Store (in-memory, cosine similarity) ─────────────────────────────

class VectorStore:
    def __init__(self):
        self.chunks = []
        self.matrix: Optional[np.ndarray] = None

    def build(self, chunks: list, embeddings: list):
        self.chunks = chunks
        self.matrix = np.array(embeddings, dtype=np.float32)
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        self.matrix = self.matrix / norms

    def search(self, query_vec: list, top_k: int = TOP_K) -> list:
        if self.matrix is None or len(self.chunks) == 0:
            return []
        q = np.array(query_vec, dtype=np.float32)
        q_norm = q / (np.linalg.norm(q) + 1e-10)
        scores = self.matrix @ q_norm
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= MIN_SCORE:
                results.append({**self.chunks[idx], "score": round(score, 4)})
        return results

    def is_ready(self) -> bool:
        return self.matrix is not None and len(self.chunks) > 0

    def stats(self) -> dict:
        return {
            "total_chunks": len(self.chunks),
            "vector_dim":   int(self.matrix.shape[1]) if self.matrix is not None else 0,
        }


# ─── System Prompt ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a thorough and helpful document Q&A assistant.
Your ONLY source of knowledge is the context chunks retrieved from the uploaded PDF.

Rules:
1. Answer ONLY from the provided context. Do NOT use outside knowledge.
2. Give DETAILED, COMPLETE answers. Do not truncate or summarize excessively — include
   all relevant definitions, explanations, examples, and sub-points from the context.
3. Use structured formatting: use bullet points, numbered lists, and sub-headings where
   the content naturally calls for it (e.g. types, operations, algorithms, applications).
4. Always cite the page number(s) (e.g., "According to page 7...").
5. If the context contains multiple relevant sections, synthesize all of them into a
   single comprehensive answer — do not stop at the first mention.
6. If the answer is not found in the context at all, say exactly:
   "I couldn't find relevant information in the uploaded PDF for this question."
7. If the question is completely unrelated to the document, politely decline.
"""


# ─── RAG Agent ────────────────────────────────────────────────────────────────

class RAGAgent:
    """Full RAG pipeline: PDF → chunk → embed → store → retrieve → answer."""

    def __init__(self, api_key: str):
        self.client   = genai.Client(api_key=api_key)
        self.store    = VectorStore()
        self.pdf_meta = {}
        self.history  = []

    def ingest_pdf(self, pdf_bytes: bytes, progress_callback=None) -> dict:
        def log(msg):
            if progress_callback:
                progress_callback(msg)

        log("Extracting text from PDF…")
        self.pdf_meta = get_pdf_metadata(pdf_bytes)
        raw_text = extract_text_from_pdf(pdf_bytes)

        if not raw_text.strip():
            raise ValueError("No extractable text found. The PDF may be scanned/image-only.")

        log(f"Chunking text ({len(raw_text):,} chars)…")
        chunks = chunk_text(raw_text)

        log(f"Embedding {len(chunks)} chunks via Gemini…")
        texts = [c["text"] for c in chunks]
        embeddings = embed_texts(self.client, texts)

        log("Building vector index…")
        self.store.build(chunks, embeddings)
        self.history = []

        stats = {**self.pdf_meta, **self.store.stats(), "char_count": len(raw_text)}
        log("Ready ✓")
        return stats

    def query(self, question: str) -> dict:
        if not self.store.is_ready():
            return {"answer": "Please upload a PDF first.", "sources": [], "retrieved_chunks": []}

        q_vec = embed_query(self.client, question)
        hits  = self.store.search(q_vec, top_k=TOP_K)

        if not hits:
            return {
                "answer":           "I couldn't find relevant information in the uploaded PDF for this question.",
                "sources":          [],
                "retrieved_chunks": [],
            }

        # Deduplicate chunks by content similarity (avoid near-duplicate chunks)
        seen_starts = set()
        unique_hits = []
        for h in hits:
            key = h["text"][:80]
            if key not in seen_starts:
                seen_starts.add(key)
                unique_hits.append(h)
        hits = unique_hits

        context_parts = [
            f"[Chunk {h['chunk_id']} | Page ~{h['page_hint']} | Relevance {h['score']}]\n{h['text']}"
            for h in hits
        ]
        context_block = "\n\n---\n\n".join(context_parts)

        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in self.history[-6:]
        )

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"=== RETRIEVED CONTEXT FROM PDF ===\n{context_block}\n\n"
            f"=== CONVERSATION HISTORY ===\n{history_text}\n\n"
            f"=== USER QUESTION ===\n{question}\n\n"
            f"=== DETAILED ANSWER (from PDF context only, be thorough and complete) ==="
        )

        response = self.client.models.generate_content(
            model=CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                max_output_tokens=2048,        # ↑ allow longer answers
                temperature=0.2,               # low temp = factual, consistent
            ),
        )
        answer = response.text.strip()

        self.history.append({"role": "user",      "content": question})
        self.history.append({"role": "assistant", "content": answer})

        return {
            "answer":           answer,
            "sources":          [{"page": h["page_hint"], "score": h["score"]} for h in hits],
            "retrieved_chunks": hits,
        }

    # def query(self, question: str) -> dict:
    # # ... (rest of your retrieval logic) ...

    # # Add a retry loop for 503 errors
    #     for attempt in range(3):
    #         try:
    #             response = self.client.models.generate_content(
    #                 model=CHAT_MODEL,
    #                 contents=SYSTEM_PROMPT,
    #                 config=types.GenerateContentConfig(
    #                     max_output_tokens=2048,
    #                     temperature=0.2,
    #                 ),
    #             )
    #             answer = response.text.strip()
    #             break # Success!
    #         except Exception as e:
    #             if "503" in str(e) and attempt < 2:
    #                 time.sleep(2) # Wait 2 seconds and try again
    #                 continue
    #             else:
    #                 raise e

    def reset(self):
        self.store    = VectorStore()
        self.pdf_meta = {}
        self.history  = []