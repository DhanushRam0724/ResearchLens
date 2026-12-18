"""Project-relative paths; tolerate the existing Windows folder capitalization."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]

def child(parent: Path, name: str) -> Path:
    exact = parent / name
    if exact.exists() or not parent.is_dir():
        return exact
    matches = [p for p in parent.iterdir() if p.name.casefold() == name.casefold()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous directory name: {name}")
    return matches[0] if matches else exact

DATA = child(ROOT, "Data")
PAPERS = child(DATA, "Papers")
EXTRACTED = child(DATA, "extracted")
CHUNKS = child(DATA, "chunks")
METADATA_DIR = child(DATA, "Metadata")
VECTOR_DIR = child(DATA, "vector_store")
FAISS_FILE = VECTOR_DIR / "index.faiss"
METADATA_FILE = VECTOR_DIR / "metadata.pkl"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

def gemini_settings():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    return os.getenv("GEMINI_API_KEY", "").strip(), os.getenv(
        "GEMINI_MODEL", "gemini-3.5-flash-lite"
    ).strip()

def arxiv_link(paper):
    import re
    pid = str(paper.get("paper_id", ""))
    if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", pid):
        return f"https://arxiv.org/abs/{pid}"
    return None

def local_pdf(paper):
    # The filename must be a single local basename; never follow an arbitrary path.
    name = str(paper.get("source") or "")
    if not name or "/" in name or "\\" in name or not name.lower().endswith(".pdf"):
        return None
    path = PAPERS / name
    return path if path.is_file() else None
