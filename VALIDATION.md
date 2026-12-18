# Source review and validation

## Confirmed from the uploaded source
- Original requirements.txt was empty.
- Existing embedding model: BAAI/bge-small-en-v1.5, normalized vectors, FAISS IndexFlatIP.
- Original frontend retrieved twice, used chunks.jsonl for the library, and had no PDF upload tab.
- Original pipeline created Gemini client at import time and model setting was hardcoded.
- Evaluation results recomputed from the supplied ranks and labels: precision@5 0.60, recall@5 1.00, MRR@5 1.00, hit rate@5 1.00, precision@10 0.30, recall@10 1.00, MRR@10 1.00, hit rate@10 1.00. Recall is pooled.

## Checks performed in this workspace
- All Python modules compile.
- 12 offline unittest cases passed; FAISS and embedding operations simulated where needed. PDF extraction used real PyMuPDF with generated test documents.
- Existing files and corpus are not edited by the update ZIP; installing the overlay replaces source/configuration files only.
- Source scan excludes recorded API keys, raw paper text, private environment, bytecode, full candidate reports and local data directory.

## Not yet verified
- Real FAISS file, metadata content and vector alignment on the user's machine.
- Actual BGE model load and PDF vector indexing using the user's exact installed dependencies.
- Live Gemini generation and current model availability.
- Streamlit visual rendering, fresh cross-platform dependency installation, GitHub push and hosted deployment.
- Independent held-out retrieval evaluation, factual answer quality, and redistribution licenses for the local corpus.

Run the commands in README.md and complete the manual review checklist before publishing.
