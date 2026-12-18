"""Run locally without rebuilding the corpus. Use --search to exercise embeddings."""
import argparse
from config import FAISS_FILE, METADATA_FILE, MODEL_NAME, gemini_settings
from retriever import get_corpus, retrieve, paper_library

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    if not FAISS_FILE.is_file() or not METADATA_FILE.is_file():
        raise SystemExit("Missing local index or metadata. Restore Data/vector_store; uploads are still available.")
    store = get_corpus()
    print(f"FAISS vectors: {store.index.ntotal}; dimensions: {store.index.d}")
    print(f"Metadata rows: {len(store.metadata)}; indexed papers: {len(paper_library(store.metadata))}")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Gemini key configured: {bool(gemini_settings()[0] and gemini_settings()[0] != 'your_api_key_here')}")
    if args.search:
        results = retrieve("What are the limitations of retrieval augmented generation?", 5)
        if not results:
            raise SystemExit("No results from search.")
        for row in results:
            print(f"{row['score']:.4f} | {row['title']} | PDF page {row['page']}")
    print("Local store checks passed.")

if __name__ == "__main__":
    main()
