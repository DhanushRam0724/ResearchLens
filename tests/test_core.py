"""Offline regression tests; no downloaded model, corpus, FAISS binary or API needed."""
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import child, arxiv_link
from retriever import VectorStore, load_metadata, retrieve, paper_library
from pdf_upload import extract_chunks, pdf_id
from rag_pipeline import generate_answer, validate_citations, link_citations, INSUFFICIENT
from evaluate_rag import metrics_at_k

def chunk(n=0, pid="2411.12345v2", page=2):
    return dict(chunk_id=f"{pid}_p{page}_chunk{n:03d}", paper_id=pid,
                title="Example Research", source=f"{pid}.pdf", page=page, text="Example evidence")

class FakeIndex:
    d = 2
    def __init__(self, scores):
        self.scores = scores
        self.ntotal = len(scores)
    def search(self, embedding, k):
        order = np.argsort(self.scores)[::-1][:k]
        return np.array([[self.scores[i] for i in order]]), np.array([order])

def make_pdf(texts):
    with fitz.open() as doc:
        for value in texts:
            page = doc.new_page()
            page.insert_text((50,50), value)
        return doc.tobytes()

class CoreTests(unittest.TestCase):
    def test_metadata_plain_data_and_malicious_pickle(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "metadata.pkl"
            path.write_bytes(pickle.dumps([chunk()]))
            self.assertEqual(load_metadata(path), [chunk()])
            path.write_bytes(pickle.dumps([chunk(),chunk()]))
            with self.assertRaises(ValueError):
                load_metadata(path)
            path.write_bytes(pickle.dumps([Path("unexpected")]))
            with self.assertRaises(pickle.UnpicklingError):
                load_metadata(path)

    def test_windows_style_data_case(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "Data").mkdir()
            self.assertEqual(child(folder, "data"), folder/"Data")
            self.assertEqual(child(folder,"missing"),folder/"missing")

    def test_count_mismatch(self):
        with self.assertRaises(ValueError):
            VectorStore(FakeIndex([.5]), [])

    def test_dimension_mismatch(self):
        store=VectorStore(FakeIndex([.5]),[chunk()])
        with self.assertRaises(ValueError):
            store.search_embedding(np.array([[1,2,3]]),1)

    def test_combined_search_orders_and_deduplicates(self):
        shared = chunk()
        base = VectorStore(FakeIndex([.8,.7]), [shared,chunk(1)])
        uploaded = VectorStore(FakeIndex([.9,.95]), [shared,chunk(2,"upload-foo")])
        with patch("retriever.get_corpus",return_value=base), patch("retriever.encode",return_value=np.array([[1.,0.]],dtype=np.float32)) as enc:
            results=retrieve("question",3,[uploaded],True)
        self.assertEqual([r["score"] for r in results],[.95,.9,.7])
        self.assertEqual(len({r["chunk_id"] for r in results}),3)
        enc.assert_called_once_with(["question"])

    def test_upload_only_without_base(self):
        base=VectorStore(FakeIndex([.8]),[chunk()])
        with patch("retriever.get_corpus",side_effect=AssertionError("must not load")):
            with patch("retriever.encode",return_value=np.array([[1.,0.]],dtype=np.float32)):
                self.assertEqual(len(retrieve("question",5,[base],False)),1)

    def test_pdf_pages_and_identity(self):
        data=make_pdf(["Page one evidence","Page two evidence"])
        chunks=extract_chunks(data,"example.pdf")
        self.assertEqual([c["page"] for c in chunks],[1,2])
        self.assertTrue(all(c["paper_id"]==pdf_id(data) for c in chunks))
        self.assertEqual(len({c["chunk_id"] for c in chunks}),2)

    def test_invalid_pdf_and_blank_scanned_page(self):
        with self.assertRaises(ValueError): extract_chunks(b"bad","bad.pdf")
        with self.assertRaises(ValueError): extract_chunks(make_pdf([""]),"empty.pdf")

    def test_citation_grounding_contract(self):
        evidence=[chunk(page=2)]
        answer=generate_answer("question",evidence,lambda prompt:"Example finding [Source 1, p. 2].")
        self.assertTrue(validate_citations(answer,evidence))
        self.assertIn("https://arxiv.org/pdf/2411.12345v2#page=2",link_citations(answer,evidence))
        for invalid in ("No citation", "Wrong page [Source 1, p. 3].","Bad source [Source 2, p. 2].","[Source 1, p. 2](https://invalid.example)"):
            with self.assertRaises(RuntimeError):
                generate_answer("question",evidence,lambda _:invalid)

    def test_insufficient_evidence(self):
        self.assertEqual(generate_answer("question",[],lambda _:self.fail("called API")),INSUFFICIENT)
        self.assertEqual(generate_answer("question",[chunk()],lambda _:"INSUFFICIENT_EVIDENCE"),INSUFFICIENT)

    def test_library_uses_indexed_metadata(self):
        rows=paper_library([chunk(0),chunk(1)])
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["chunks"],2)
        self.assertEqual(arxiv_link(rows[0]),"https://arxiv.org/abs/2411.12345v2")
        self.assertIsNone(arxiv_link({"paper_id":"upload-foo"}))

    def test_metrics_and_saved_benchmark(self):
        self.assertEqual(metrics_at_k(["a","b"],{"a","c"},2),
            {"precision@2":.5,"recall@2":.5,"mrr@2":1.,"hit_rate@2":1.})
        result=json.loads((ROOT/"evaluation"/"summary.json").read_text())
        self.assertEqual(result["questions_scored"],10)
        self.assertEqual(result["macro_average"]["precision@5"],.6)

if __name__ == "__main__":
    unittest.main()
