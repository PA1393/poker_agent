"""Ingest poker strategy docs into a Chroma collection for the RAG agent.

Run once: python ingest.py
Idempotent — re-runs exit early if the collection already has data.
"""
import os
import re
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

# --- A. LOAD: env + clients (initialized once, at module scope) -----------
load_dotenv()

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="poker_strategy")

DOCS_DIR = Path("./docs")
EMBED_MODEL = "text-embedding-3-small"
MIN_CHUNK_CHARS = 50

# A subsection marker is a line consisting solely of [TEXT], e.g.
# "[POSITION: BTN / BUTTON]" or "[CASE STUDY: 001 - ...]". Top-level
# "=== ... ===" dividers are intentionally ignored — they're file headers.
SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")


# --- B. IDEMPOTENCY CHECK -------------------------------------------------
if collection.count() > 0:
    print("Database already populated. Skipping ingestion.")
    sys.exit(0)


# --- D. CHUNK -------------------------------------------------------------
def chunk_document(text):
    """Split text on [SECTION] markers; fall back to blank-line paragraphs.

    Each [SECTION] marker starts a chunk that runs until the next marker
    (or EOF), keeping bullet lists and data tables intact. Returns a list
    of (section_header, chunk_text) tuples, each at least MIN_CHUNK_CHARS.
    """
    lines = text.splitlines()
    markers = []
    for i, line in enumerate(lines):
        match = SECTION_RE.match(line)
        if match:
            markers.append((i, match.group(1).strip()))

    # Fallback when a file has no [SECTION] markers.
    if not markers:
        chunks = []
        for para in text.split("\n\n"):
            para = para.strip()
            if len(para) >= MIN_CHUNK_CHARS:
                chunks.append(("general", para))
        return chunks

    chunks = []
    for idx, (line_no, header) in enumerate(markers):
        end = markers[idx + 1][0] if idx + 1 < len(markers) else len(lines)
        body = "\n".join(lines[line_no:end]).strip()
        if len(body) >= MIN_CHUNK_CHARS:
            chunks.append((header, body))
    return chunks


# --- E. EMBED -------------------------------------------------------------
def embed(text):
    """One embedding call per chunk against text-embedding-3-small."""
    response = openai_client.embeddings.create(model=EMBED_MODEL, input=text)
    return response.data[0].embedding


# --- C / F. SCAN docs/, chunk, embed, and store ---------------------------
total_chunks = 0

for path in sorted(DOCS_DIR.iterdir()):
    # Process only .txt; skip everything else silently.
    if path.suffix != ".txt":
        continue

    print(f"Processing: {path.name}")
    chunks = chunk_document(path.read_text(encoding="utf-8"))
    print(f"  chunks produced: {len(chunks)}")

    if not chunks:
        continue

    ids, documents, embeddings, metadatas = [], [], [], []
    for i, (header, body) in enumerate(chunks):
        ids.append(f"{path.name}_{i}")
        documents.append(body)
        embeddings.append(embed(body))
        metadatas.append({"source_file": path.name, "section_header": header})

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    total_chunks += len(chunks)


# --- G. FINAL PROGRESS LOG ------------------------------------------------
print(f"\nTotal chunks stored this run: {total_chunks}")
print(f"Final collection count: {collection.count()}")
