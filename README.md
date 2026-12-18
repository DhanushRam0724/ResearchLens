# ResearchLens

**An evidence-grounded AI research assistant for academic literature.**

ResearchLens helps researchers and students search academic papers, compare findings, and inspect the evidence behind generated answers. It uses retrieval-augmented generation (RAG) to combine page-aware PDF processing, dense semantic retrieval with FAISS, and Gemini-powered generation in a Streamlit workspace.

Rather than treating an LLM response as a standalone answer, ResearchLens returns the retrieved passages alongside numbered, page-level citations that readers can verify.

## Project at a glance

| Verified local corpus | Retrieval benchmark | Engineering |
| :--- | :--- | :--- |
| 198 indexed academic papers | 10 manually labeled questions | 12/12 automated tests passed |
| 13,727 indexed text chunks | Precision@5: 0.60 | Page-aware chunking |
| 384-dimensional embeddings | Pooled Recall@5: 1.00 | Session-isolated PDF indexing |

The figures above were verified in the local Windows environment on **18 December 2026**. A public clone contains the application and corpus manifest, not the original private vector store.

## Features

- **Research assistant:** Ask natural-language questions and receive answers based on retrieved excerpts.
- **Evidence-first search:** Retrieve ranked passages without a Gemini API key.
- **Page-level citations:** Resolve numbered citations to the actual retrieved source metadata. Recognized arXiv IDs link to the source PDF version and physical page.
- **PDF upload:** Index new text-based PDFs in a session-local FAISS store without modifying the original research corpus.
- **Flexible retrieval:** Search the local research corpus, uploaded PDFs, or both.
- **Paper library:** Search indexed papers by title, author and ID, with publication-year filtering when metadata is available.
- **Evaluation dashboard:** Explore Precision@K, Pooled Recall@K, MRR@K and Hit Rate@K.
- **User interface:** Light and dark appearances, source previews and downloadable answers with references.

## System architecture

```mermaid
flowchart TD
    subgraph Corpus["Offline corpus preparation"]
        A["Academic PDFs"] --> B["Page-level text extraction"]
        B --> C["Cleaning and overlapping chunks"]
        C --> D["BGE embeddings"]
        D --> E["FAISS index + chunk metadata"]
    end

    subgraph Session["Session-local PDF ingestion"]
        U["User-uploaded PDFs"] --> V["Validate, extract and chunk"]
        V --> W["BGE embeddings"]
        W --> X["Session FAISS index"]
    end

    Q["Research question"] --> F["Query embedding"]
    F --> R["Similarity search and top-K ranking"]
    E --> R
    X --> R
    R --> S["Numbered source passages"]
    S --> T["Gemini generation"]
    T --> Y["Citation normalization and validation"]
    Y --> Z["Answer with page-level references"]
    S --> Z
```

### How it works

1. **Ingestion:** Extract text from each PDF page and split it into overlapping chunks while retaining the paper ID, chunk ID and page number.
2. **Embedding:** Encode chunks using `BAAI/bge-small-en-v1.5` and normalize the 384-dimensional vectors.
3. **Retrieval:** Use FAISS inner-product search to rank passages by semantic similarity. For normalized embeddings, inner product corresponds to cosine similarity.
4. **Generation:** Supply the selected excerpts to Gemini as numbered sources along with the research question.
5. **Citation handling:** Resolve short source tags to the original metadata, validate source IDs and pages, and retry once if citation validation fails.
6. **Presentation:** Show the answer and the exact evidence used for generation, including similarity scores and source links.

Citation validation verifies references to retrieved sources, not whether every generated claim is factually supported.

## Technology stack

| Layer | Technology |
| :--- | :--- |
| Language | Python 3.13 |
| Frontend | Streamlit |
| Data collection | arXiv API |
| PDF extraction | PyMuPDF |
| Offline text chunking | LangChain text splitters |
| Embeddings | Sentence Transformers · BAAI/bge-small-en-v1.5 |
| Vector search | FAISS · IndexFlatIP |
| Numerical processing | NumPy, PyTorch |
| Answer generation | Google Gemini · google-genai |
| Configuration | python-dotenv |
| Evaluation | JSON benchmarks and Python unittest |

## Getting started

### Prerequisites

- Python 3.13 (the version verified in the development environment)
- Internet connection for the initial embedding model download
- A Gemini API key for answer generation; optional for evidence-only search

The direct dependencies are pinned in `requirements.txt` based on the verified Windows environment. Availability of the same package versions on other operating systems has not yet been verified.

### 1. Set up a Python environment

From the cloned project directory:

```powershell
conda create -n researchlens python=3.13 -y
conda activate researchlens
python -m pip install -r requirements.txt
```

Alternatively, use Python's built-in `venv` and install the same requirements.

### 2. Configure Gemini (optional)

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Set the following values in your private `.env` file:

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Use a model available to your API key. The example model is configurable, not a guarantee of availability.

```bash
python src/check_models.py
```

Never commit `.env` or embed a real key in the source code.

### 3. Launch ResearchLens

```bash
python -m streamlit run app.py
```

Open the local address displayed in the terminal. The public repository works in **upload-only mode** without the original corpus:

1. Open **Upload papers** and index a text-based PDF.
2. Open **Research assistant**.
3. Select **Uploaded PDFs** as the search scope.
4. Enter a question and select **Generate answer** or **Search evidence only**.
5. Inspect the retrieved evidence and citation pages.

Each session supports up to five uploaded PDFs, with a limit of 20 MiB and 250 pages per file. Scanned image-only PDFs require external OCR.

### Example questions

- What are the major challenges of evaluating retrieval-augmented generation?
- How does retrieval quality influence factual accuracy?
- Compare dense and sparse retrieval approaches in the uploaded literature.

The relevance of each answer depends on the papers available in the selected search scope.

## Dataset and reproducibility

The original local corpus contains **198 indexed arXiv papers and 13,727 embeddings**. The public [corpus manifest](corpus_manifest.json) lists the paper identifiers without including the raw text or PDFs.

The private corpus is not bundled with the repository. To use an existing compatible local corpus, restore its matched FAISS index and metadata files to:

```text
Data/
└── vector_store/
    ├── index.faiss
    └── metadata.pkl
```

Optional catalog metadata can be restored under `Data/Metadata/`, and local PDFs under `Data/Papers/`. Check that the index and metadata correspond to the same embedding model and chunk ordering:

```bash
python src/check_project.py --search
```

The offline corpus-building pipeline is also available:

```bash
python -m pip install -r requirements-data.txt
python scripts/download_papers.py
python src/extract_text.py
python src/clean_and_chunk.py
python src/create_embeddings.py
```

**Reproducibility note:** The download script performs a live topic search, not an exact replay of the corpus manifest. The resulting corpus and retrieval metrics may differ. To reproduce the original benchmark, retain the original paper versions, embedding model revision, chunk order, index and corresponding relevance labels. Back up existing artifacts before rebuilding; the embedding script refuses to overwrite an existing vector store.

## Retrieval evaluation

The retrieval layer was evaluated on 10 manually labeled research questions. The benchmark was rerun locally against the existing FAISS corpus, reproducing the original results.

| Metric | Top 5 | Top 10 |
| :--- | ---: | ---: |
| Precision@K | 0.60 | 0.30 |
| Pooled Recall@K | 1.00 | 1.00 |
| Mean Reciprocal Rank (MRR@K) | 1.00 | 1.00 |
| Hit Rate@K | 1.00 | 1.00 |

- **Precision@K:** Proportion of retrieved results identified as relevant within the top K.
- **Pooled Recall@K:** Proportion of the manually labeled relevant chunks recovered within the top K.
- **MRR@K:** Mean reciprocal rank of the first labeled relevant result.
- **Hit Rate@K:** Proportion of questions with at least one labeled relevant retrieved result.

These are **preliminary retrieval results, not measures of overall answer accuracy**. Labels were selected through candidate inspection, which introduces pooling and selection bias. Exhaustive corpus-wide relevance was not established, and independent held-out evaluation is still a future improvement.

See the [aggregate benchmark results](evaluation/summary.json), [labeled test questions](evaluation/test_questions.json), and [manual answer review checklist](evaluation/answer_review.md).

### Run the benchmark and tests

```bash
python -m unittest discover -s tests -v
python src/evaluate_rag.py --mode evaluate
```

The benchmark requires the matching original local vector store and labels. The unit tests use small synthetic fixtures or simulated retrieval components and do not require a live Gemini request.

The latest local verification passed all **12 automated tests**, including citation validity, vector/metadata compatibility checks, PDF page identity, combined retrieval, upload-only behavior and metric calculation.

## Repository structure

```text
ResearchLens/
├── app.py                     # Streamlit frontend
├── main.py                    # Alternative launcher
├── .env.example               # Example configuration
├── .streamlit/
│   └── config.toml            # Streamlit settings
├── corpus_manifest.json       # IDs of the original indexed papers
├── requirements.txt           # Runtime dependencies
├── requirements-data.txt      # Corpus-building dependencies
├── src/
│   ├── config.py              # Model and path configuration
│   ├── retriever.py           # FAISS search and paper library
│   ├── rag_pipeline.py        # Grounded generation and citation handling
│   ├── pdf_upload.py          # Session-local PDF ingestion
│   ├── extract_text.py        # Offline PDF extraction
│   ├── clean_and_chunk.py     # Text preparation
│   ├── create_embeddings.py   # Offline vector index generation
│   ├── fix_metadata.py        # Optional metadata repair
│   ├── evaluate_rag.py        # Retrieval benchmark
│   ├── check_project.py       # Local vector-store validation
│   ├── check_models.py        # Available Gemini models
│   └── test_gemini.py         # Live API smoke test
├── scripts/
│   ├── download_papers.py
│   └── export_manifest.py
├── evaluation/
│   ├── test_questions.json
│   ├── summary.json
│   └── answer_review.md
├── tests/
│   └── test_core.py
└── VALIDATION.md
```

## Privacy, limitations and deployment

- API keys and local corpus artifacts are excluded using `.gitignore`.
- Uploaded documents and their vectors remain in application-session memory. When answer generation is requested, selected passage text is sent to Gemini. Do not upload sensitive material unless authorized.
- Similarity scores are ranking scores, not calibrated probabilities of factual accuracy.
- Source citation validation cannot eliminate all hallucinations. Readers should verify the cited passages.
- PDF extraction depends on selectable text and may struggle with complex layouts, tables and scanned pages.
- The original research papers, extracted text, vector metadata and detailed candidate reports are not redistributed. Paper and embedding-model licenses apply separately.
- A hosted upload-only instance can use `app.py` as its entry point with protected Gemini configuration. Hosting, cross-platform dependency compatibility and resource limits still require verification.

## Future improvements

- Hybrid dense and keyword retrieval with reranking.
- Independent held-out relevance and answer-faithfulness evaluation.
- More comprehensive PDF metadata and table extraction.
- Persistent user-managed collections with explicit access controls.
- Cloud deployment and continuous integration.

<!-- Optional: after saving clear, current project screenshots in assets/, add a
     Screenshots section with relative image links. No missing images are rendered. -->
