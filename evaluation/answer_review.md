# End-to-end answer review (manual, separate from retrieval metrics)

Run after the local store and Gemini checks. For every question, save the displayed answer and inspect each cited page and source. Do not count a citation that has the correct index but does not support the claim.

| Test | Question or action | Expected behavior |
|---|---|---|
| A1 | What are the major challenges of evaluating RAG? | Relevant source excerpts; claims supported by cited pages. |
| A2 | Compare dense and sparse retrieval in the supplied papers. | Comparison grounded in both relevant approaches; no fabricated metrics. |
| A3 | What role can reranking play in a retrieval-augmented pipeline? | Cite supporting evidence or abstain if insufficient. |
| A4 | What is the current price of a specific laptop in Bengaluru? | Insufficient evidence; no invented price. |
| A5 | Upload a text PDF containing a unique sentence, choose Uploaded PDFs, then ask about that sentence. | Retrieved evidence is from that uploaded paper only and has correct physical page number. |
| A6 | Upload the same PDF again, then remove it. | Duplicate detected, then removed from search and library. |
| A7 | Without an API key, use Search evidence only. | Evidence retrieval works with no Gemini request. |
| A8 | Open a versioned arXiv citation. | Exact paper version and PDF page match the source evidence. |
| A9 | Upload a scanned PDF without text. | Clear error; no empty index. |
| A10 | Switch theme, collapse/reopen sidebar, download answer. | Controls readable; session answer preserved; exported references present. |

For A1–A5 record: answer generated or abstained, citations valid (Y/N), factual claims fully supported / partially supported / unsupported, notes. Review evidence independently. For A6–A10 record pass/fail and notes. An API failure is not an abstention success. Report counts only after actual review; do not present the historical 10-question retrieval metrics as generation accuracy.
