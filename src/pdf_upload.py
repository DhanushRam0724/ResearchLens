"""Session-local PDF indexing; uploaded documents never write to the shared corpus."""
import hashlib
from pathlib import Path
import re
from retriever import VectorStore, encode

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 250
MAX_CHUNKS = 2000

def pdf_id(data):
    return "upload-" + hashlib.sha256(data).hexdigest()

def extract_chunks(data, filename):
    import fitz
    if not data or len(data) > MAX_BYTES:
        raise ValueError("PDF must be nonempty and at most 20 MiB.")
    if not data.startswith(b"%PDF-"):
        raise ValueError("File is not a recognized PDF.")
    pid = pdf_id(data)
    chunks = []
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if len(doc) > MAX_PAGES:
            raise ValueError("PDF exceeds the 250-page limit.")
        title = (doc.metadata or {}).get("title") or Path(filename).stem
        for page_no, page in enumerate(doc, 1):
            text = re.sub(r"\s+", " ", page.get_text("text")).strip()
            # Split each page individually; use 200 characters of overlap.
            start, chunk_no = 0, 0
            while start < len(text):
                end = min(start + 1200, len(text))
                if end < len(text):
                    boundary = text.rfind(" ", start + 800, end)
                    if boundary > start:
                        end = boundary
                part = text[start:end].strip()
                if part:
                    chunks.append(dict(chunk_id=f"{pid}_p{page_no}_chunk{chunk_no:03d}",
                                       paper_id=pid, title=title, year=None, source=filename,
                                       page=page_no, chunk_index=chunk_no, text=part))
                    if len(chunks) > MAX_CHUNKS:
                        raise ValueError("PDF has too much extracted text.")
                    chunk_no += 1
                if end == len(text):
                    break
                start = end - 200
    if not chunks:
        raise ValueError("No selectable text found. Scanned PDFs require OCR before upload.")
    return chunks

def index_pdf(data, filename):
    import faiss
    chunks = extract_chunks(data, filename)
    vectors = encode([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return VectorStore(index, chunks)
