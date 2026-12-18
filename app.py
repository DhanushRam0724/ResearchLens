"""ResearchLens — Streamlit interface for local papers and session-only PDF uploads."""
import json
import sys
from html import escape
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from config import FAISS_FILE, METADATA_FILE, METADATA_DIR, arxiv_link, gemini_settings, local_pdf
from pdf_upload import MAX_BYTES, index_pdf, pdf_id
from retriever import load_metadata, paper_library, retrieve
from rag_pipeline import cited_sources, generate_answer, link_citations

st.set_page_config(page_title="ResearchLens", page_icon="🔬", layout="wide",
                   initial_sidebar_state="expanded")

for key, default in {"dark_mode": True, "question": "", "run": None, "uploads": {}}.items():
    if key not in st.session_state:
        st.session_state[key] = default

dark = st.session_state.dark_mode
colors = (
    {"bg":"#0c1512","panel":"#14231c","sidebar":"#101e18","text":"#ecf5ef","muted":"#adC1b3","border":"#345044","input":"#1a2b23","accent":"#64e5a3","button":"#146d47"}
    if dark else
    {"bg":"#f7faf8","panel":"#ffffff","sidebar":"#eaf3ed","text":"#17291f","muted":"#496657","border":"#caddd1","input":"#ffffff","accent":"#067347","button":"#08754a"}
)
# Native Streamlit has a dark base theme; explicitly style its light-mode widgets.
# The overrides are omitted entirely in dark mode.
light_css = "" if dark else """
.stApp { color-scheme: light; }
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: #385448 !important;
    opacity: 1 !important;
}
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] *,
[data-testid="stRadio"] label,
[data-testid="stCheckbox"] label,
[data-testid="stToggle"] label,
[data-testid="stSlider"] label,
[data-testid="stSlider"] [data-testid="stThumbValue"] {
    color: #17291f !important;
    opacity: 1 !important;
}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stText"],
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileData"] {
    color: #17291f !important;
}
[data-testid="stAlert"],
[data-testid="stAlertContainer"],
[data-testid="stAlert"] [data-baseweb="notification"],
[data-testid="stAlertContainer"] [data-baseweb="notification"],
[data-testid="stAlert"] [role="alert"] {
    background: #fff8e6 !important;
    color: #47340e !important;
    border-radius: 12px !important;
}
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] * {
    color: #47340e !important;
    opacity: 1 !important;
}
[data-testid="stAlert"] a, [data-testid="stAlertContainer"] a {
    color: #065b35 !important;
    text-decoration: underline;
}
[data-baseweb="popover"] ul,
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="menu"],
[data-baseweb="select"] [role="combobox"] {
    background: #ffffff !important;
    color: #17291f !important;
}
[data-baseweb="popover"] [role="option"] {
    background: #ffffff !important;
    color: #17291f !important;
}
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="popover"] [role="option"][aria-selected="true"] {
    background: #deefe5 !important;
    color: #073e29 !important;
}
textarea, input {
    -webkit-text-fill-color: #17291f;
    caret-color: #067347;
}
textarea::placeholder, input::placeholder {
    -webkit-text-fill-color: #385448;
    color: #385448 !important;
    opacity: 1 !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small {
    color: #385448 !important;
    opacity: 1 !important;
}
[data-testid="stButton"] button[kind="primary"] *,
[data-testid="stDownloadButton"] button *,
[data-testid="stLinkButton"] a *,
[data-testid="stFileUploaderDropzone"] button * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff;
}
[data-testid="stButton"] button[kind="secondary"] *,
[data-testid="stExpander"] summary * {
    color: #17291f !important;
}
[data-testid="stButton"] button:disabled,
[data-testid="stDownloadButton"] button:disabled {
    background: #e5eee8 !important;
    color: #385448 !important;
    opacity: 1 !important;
}
[data-testid="stButton"] button:disabled *,
[data-testid="stDownloadButton"] button:disabled * {
    color: #385448 !important;
    -webkit-text-fill-color: #385448;
}
[data-testid="stMarkdownContainer"] a { color: #065b35 !important; }
[data-testid="stTabs"] [role="tab"] * {color: #385448 !important;}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] * {color: #065b35 !important;}
.rl-table-wrap { overflow-x: auto; border: 1px solid #caddd1; border-radius: 12px; }
.rl-eval-table { width: 100%; border-collapse: collapse; color: #17291f; background: #ffffff; font-size: 1rem; }
.rl-eval-table th { background: #e5f1e9; color: #173c2b; font-weight: 650; text-align: left; }
.rl-eval-table th, .rl-eval-table td { padding: 14px 18px; border: 0; border-bottom: 1px solid #d9e5de; }
.rl-eval-table tr:last-child td { border-bottom: 0; }
.rl-eval-table tbody tr:nth-child(even) { background: #f5faf7; }
.rl-eval-table th:not(:first-child), .rl-eval-table td:not(:first-child) { text-align: right; font-variant-numeric: tabular-nums; }

/* Native menu toggle (including icons rendered as Material-symbol text). */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarHeader"] {
    visibility: visible !important;
    opacity: 1 !important;
}
:is(button[data-testid="stSidebarCollapseButton"],
    button[data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"] button,
    button[aria-label="Collapse sidebar" i],
    button[aria-label="Expand sidebar" i],
    button[aria-label="Open sidebar" i]) {
    background: #ffffff !important;
    color: #065b35 !important;
    border: 1px solid #5e8b72 !important;
    border-radius: 9px !important;
    min-height: 36px !important;
    min-width: 36px !important;
    opacity: 1 !important;
    visibility: visible !important;
}
:is(button[data-testid="stSidebarCollapseButton"],
    button[data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"] button,
    button[aria-label="Collapse sidebar" i],
    button[aria-label="Expand sidebar" i],
    button[aria-label="Open sidebar" i]) :is(span, i, svg) {
    color: #065b35 !important;
    -webkit-text-fill-color: #065b35 !important;
    opacity: 1 !important;
    visibility: visible !important;
}
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg {
    color: #065b35 !important;
    stroke: currentColor !important;
}
:is(button[data-testid="stSidebarCollapseButton"],
    button[data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebarCollapsedControl"] button):hover {
    background: #e0f0e7 !important;
}
/* Support alternate native sidebar-button test IDs used across Streamlit releases. */
:is([data-testid="stSidebarHeader"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"]) button,
:is([data-testid="stExpandSidebarButton"],[data-testid="stCollapseSidebarButton"],
    button[aria-label="Show sidebar" i],button[aria-label="Hide sidebar" i]) {
    background: #ffffff !important;
    color: #065b35 !important;
    border: 1px solid #5e8b72 !important;
    border-radius: 9px !important;
    min-width: 36px !important;
    min-height: 36px !important;
    visibility: visible !important;
    opacity: 1 !important;
}
:is([data-testid="stSidebarHeader"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"],[data-testid="stExpandSidebarButton"],
    [data-testid="stCollapseSidebarButton"]) :is(span,svg,i) {
    color: #065b35 !important;
    -webkit-text-fill-color: #065b35 !important;
    opacity: 1 !important;
    visibility: visible !important;
}
/* Closed select control, including its separate arrow/icon container. */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div {
    background: #ffffff !important;
    color: #17291f !important;
    border-color: #779386 !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] svg,
[data-testid="stSelectbox"] [data-baseweb="select"] [data-testid="stIconMaterial"] {
    color: #065b35 !important;
    fill: #065b35 !important;
    opacity: 1 !important;
}
/* Menus are portal-rendered outside .stApp; style the popup itself, too. */
body :is([data-baseweb="popover"],
         [data-baseweb="menu"],
         [data-testid="stSelectboxVirtualDropdown"],
         [role="listbox"]) {
    background: #ffffff !important;
    color: #17291f !important;
    border-color: #779386 !important;
    color-scheme: light;
}
body :is([data-baseweb="popover"], [data-testid="stSelectboxVirtualDropdown"]) :is(div, ul, li, span) {
    background-color: transparent !important;
    color: #17291f !important;
    -webkit-text-fill-color: #17291f !important;
    opacity: 1 !important;
}
body :is([data-baseweb="popover"],[data-testid="stSelectboxVirtualDropdown"],[role="listbox"]) :is([role="option"],li) {
    background: #ffffff !important;
    color: #17291f !important;
    border-radius: 6px !important;
}
body :is([data-baseweb="popover"],[data-testid="stSelectboxVirtualDropdown"],[role="listbox"]) :is([role="option"],li):is(:hover,[aria-selected="true"],[aria-current="true"],:focus-visible) {
    background: #dcefe4 !important;
    color: #073e29 !important;
}
body :is([data-baseweb="popover"],[data-testid="stSelectboxVirtualDropdown"],[role="listbox"]) :is([role="option"],li):is(:hover,[aria-selected="true"],[aria-current="true"],:focus-visible) * {
    color: #073e29 !important;
    -webkit-text-fill-color: #073e29 !important;
}
/* Radio controls: do not style the outer role="radio" or the label wrapper.
   Only touch the decorative dot if its structure is a single empty inner div. */
[data-testid="stRadio"] label[data-baseweb="radio"] {
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
}
[data-testid="stRadio"] input[type="radio"] {
    background: transparent !important;
    accent-color: #08754a;
}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input[type="radio"]:not(:checked)) > div:has(> div:only-child:empty):not(:has(input, label, p, [data-testid="stMarkdownContainer"])) {
    background-color: #ffffff !important;
    border-color: #527563 !important;
    border-radius: 50% !important;
}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input[type="radio"]:checked) > div:has(> div:only-child:empty):not(:has(input, label, p, [data-testid="stMarkdownContainer"])) {
    background-color: #08754a !important;
    border-color: #08754a !important;
    border-radius: 50% !important;
}
/* The off-state sidebar switch also needs a visible track. */
[data-testid="stToggle"] label:has(input:not(:checked)) > div:first-of-type {
    background: #c7d9ce !important;
}
[data-testid="stToggle"] label:has(input:not(:checked)) > div:first-of-type > div {
    background: #ffffff !important;
    border-color: #527563 !important;
}

"""

st.markdown(f"""<style>
:root {{ --rl-bg:{colors['bg']};--rl-panel:{colors['panel']};--rl-sidebar:{colors['sidebar']};--rl-text:{colors['text']};--rl-muted:{colors['muted']};--rl-border:{colors['border']};--rl-input:{colors['input']};--rl-accent:{colors['accent']};--rl-button:{colors['button']}; }}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"] {{ background:var(--rl-bg)!important;color:var(--rl-text)!important; }}
[data-testid="stSidebar"],[data-testid="stSidebarContent"] {{background:var(--rl-sidebar)!important;}}
h1,h2,h3,h4,p,label,[data-testid="stMarkdownContainer"],[data-testid="stWidgetLabel"] {{color:var(--rl-text);}}
[data-testid="stCaptionContainer"] * {{color:var(--rl-muted)!important;}}
[data-testid="stSidebarCollapsedControl"] button,[data-testid="stSidebarCollapseButton"] button {{background:var(--rl-panel)!important;color:var(--rl-text)!important;border:1px solid var(--rl-border)!important;}}
[data-testid="stSidebarCollapsedControl"] svg,[data-testid="stSidebarCollapseButton"] svg {{color:var(--rl-text)!important;stroke:currentColor!important;}}
.block-container {{max-width:1180px;padding-top:2.2rem;}}
textarea,input,[data-baseweb="select"]>div,[data-baseweb="popover"] [role="listbox"] {{background:var(--rl-input)!important;color:var(--rl-text)!important;border-color:var(--rl-border)!important;}}
[data-baseweb="select"],[data-baseweb="select"] *,[role="option"] {{color:var(--rl-text)!important;}}
textarea::placeholder,input::placeholder {{color:var(--rl-muted)!important;}}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button, [data-testid="stLinkButton"] a {{border-radius:9px!important;font-weight:600!important;background:var(--rl-panel)!important;color:var(--rl-text)!important;border:1px solid var(--rl-border)!important;}}
[data-testid="stButton"] button[kind="primary"],[data-testid="stLinkButton"] a,[data-testid="stDownloadButton"] button {{background:var(--rl-button)!important;color:white!important;border:1px solid var(--rl-button)!important;}}
[data-testid="stButton"] button *,[data-testid="stDownloadButton"] button *,[data-testid="stLinkButton"] a * {{color:inherit!important;}}
[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover,[data-testid="stLinkButton"] a:hover {{border-color:var(--rl-accent)!important;}}
[data-testid="stExpander"],[data-testid="stMetric"] {{background:var(--rl-panel)!important;border:1px solid var(--rl-border)!important;border-radius:12px;padding:8px;}}
[data-testid="stExpander"] *,[data-testid="stMetric"] * {{color:var(--rl-text)!important;}}
[data-testid="stFileUploaderDropzone"] {{background:var(--rl-panel)!important;color:var(--rl-text)!important;border:1px dashed var(--rl-border)!important;}}
[data-testid="stFileUploaderDropzone"] button {{background:var(--rl-button)!important;color:white!important;}}
[data-testid="stTabs"] [role="tab"] {{color:var(--rl-muted)!important;}}
[data-testid="stTabs"] [aria-selected="true"] {{color:var(--rl-accent)!important;}}
a {{color:var(--rl-accent);}}
.brand {{font-size:clamp(2.5rem,6vw,5rem);line-height:1.1;font-weight:800;letter-spacing:-.07em;color:var(--rl-accent);margin:0 0 .35em;}}
.brand span {{display:inline-block;}}
.brand:hover span {{animation:bounce .8s ease both;animation-delay:calc(var(--i) * 35ms);}}
@keyframes bounce {{0%,100%{{transform:translateY(0)}}40%{{transform:translateY(10px) scaleY(1.12)}}70%{{transform:translateY(-6px)}}}}
@media(prefers-reduced-motion:reduce) {{.brand:hover span {{animation:none}}}}
{light_css}
</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def indexed_papers(index_stamp, metadata_stamp, catalog_stamp):
    # Read chunk metadata only; no embedding model startup for the library.
    return paper_library(load_metadata())

def set_question(value):
    st.session_state.question = value

def reset_run():
    st.session_state.run = None

def get_uploads():
    return st.session_state.uploads

corpus_available = FAISS_FILE.is_file() and METADATA_FILE.is_file()
key, model_name = gemini_settings()
has_key = bool(key and key != "your_api_key_here")

with st.sidebar:
    st.header("ResearchLens")
    st.toggle("Dark mode", key="dark_mode")
    st.divider()
    st.caption("Research collection")
    st.write("Local index found" if corpus_available else "Local index not configured")
    st.write(f"{len(get_uploads())} session PDF(s)")
    st.caption("Gemini configured" if has_key else "Gemini key not configured")
    st.divider()
    top_k = st.slider("Evidence chunks", 3, 15, 5)
    show_evidence = st.toggle("Show retrieved evidence", value=True)
    st.caption("Similarity measures ranking, not factual confidence.")

letters = "".join(f'<span style="--i:{i}">{ch}</span>' for i, ch in enumerate("ResearchLens"))
st.markdown(f'<div class="brand" aria-label="ResearchLens">{letters}</div>', unsafe_allow_html=True)
st.caption("Search academic papers, inspect source passages, and generate evidence-grounded answers.")
ask_tab, upload_tab, library_tab, eval_tab = st.tabs(
    ["Research assistant", "Upload papers", "Paper library", "Evaluation"]
)

with ask_tab:
    st.subheader("Ask a research question")
    scopes = []
    if corpus_available:
        scopes.append("Local research corpus")
    if get_uploads():
        scopes.append("Uploaded PDFs")
    if corpus_available and get_uploads():
        scopes.append("Both collections")
    scope = st.radio("Search scope", scopes, horizontal=True) if scopes else None
    if not scope:
        st.info("Upload a PDF or restore Data/vector_store/index.faiss and metadata.pkl to get started.")
    cols = st.columns(3)
    examples = ["What are the main limitations of RAG?",
                "How is retrieval quality evaluated?",
                "How does retrieval affect factual accuracy?"]
    for i, question in enumerate(examples):
        cols[i].button(question, key=f"example_{i}", on_click=set_question, args=(question,),
                       use_container_width=True)
    st.text_area("Research question", key="question", height=125,
                 placeholder="Ask about a method, finding, or comparison…")
    action = st.radio("Action", ["Generate answer", "Search evidence only"], horizontal=True,
                      index=0 if has_key else 1)
    if action == "Generate answer" and not has_key:
        st.info("Set GEMINI_API_KEY in .env or environment secrets to generate an answer. Evidence search works without Gemini.")
    if st.button("Search papers" if action == "Search evidence only" else "Generate research answer",
                 type="primary", use_container_width=True, disabled=not scope):
        reset_run()
        question = st.session_state.question.strip()
        if not question:
            st.warning("Enter a research question first.")
        elif len(question) > 4000:
            st.warning("Please limit the question to 4,000 characters.")
        else:
            try:
                with st.spinner("Retrieving relevant source passages…"):
                    stores = [item["store"] for item in get_uploads().values()] if scope != "Local research corpus" else []
                    evidence = retrieve(question, top_k, stores, scope != "Uploaded PDFs")
                result = {"question":question,"scope":scope,"evidence":evidence,"answer":None,"error":None}
                if action == "Generate answer":
                    try:
                        with st.spinner("Generating and checking citations…"):
                            result["answer"] = generate_answer(question, evidence)
                    except RuntimeError as exc:
                        result["error"] = str(exc)
                    except Exception:
                        result["error"] = "Gemini request failed. Check network and API configuration."
                st.session_state.run = result
            except (FileNotFoundError, ValueError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("Retrieval failed. Check installed packages, the embedding model download and vector store files.")

    if result := st.session_state.run:
        st.divider()
        st.caption(f"Question: {result['question']} · Scope: {result['scope']}")
        if result["error"]:
            st.error(result["error"])
        if result["answer"]:
            st.subheader("Research answer")
            st.markdown(link_citations(result["answer"], result["evidence"]), unsafe_allow_html=False)
            st.caption("Citation labels match the ranked evidence below. Page numbers refer to physical PDF pages; verify factual support yourself.")
            references = []
            for i, row in enumerate(result["evidence"], 1):
                references.append(f"Source {i}: {row['title']} | PDF page {row['page']} | {row['chunk_id']} | {arxiv_link(row) or row.get('source','')}")
            st.download_button("Download answer and references",
                data=f"Question: {result['question']}\n\n{result['answer']}\n\nREFERENCES\n" + "\n".join(references),
                file_name="researchlens_answer.txt", mime="text/plain")
        if not result["evidence"]:
            st.info("No evidence was retrieved.")
        if result["evidence"] and show_evidence:
            st.subheader("Retrieved evidence")
            cited = cited_sources(result["answer"] or "")
            for i, row in enumerate(result["evidence"], 1):
                marker = " · cited" if i in cited else ""
                with st.expander(f"Source {i} · {row['title']} · PDF page {row['page']}{marker}"):
                    st.caption(f"Similarity {row['score']:.3f} · {row['chunk_id']}")
                    if url := arxiv_link(row):
                        st.link_button("View exact paper version on arXiv", url)
                    uploaded = get_uploads().get(row["paper_id"])
                    if uploaded:
                        st.download_button("Download uploaded PDF", uploaded["data"],
                            file_name=uploaded["name"], mime="application/pdf", key=f"upload_source_{i}")
                    elif pdf := local_pdf(row):
                        if pdf.stat().st_size <= MAX_BYTES:
                            st.download_button("Download original PDF", pdf.read_bytes(), file_name=pdf.name,
                                mime="application/pdf", key=f"local_source_{i}")
                    st.write(row["text"])

with upload_tab:
    st.subheader("Index your own research papers")
    st.caption("Text-based PDFs, max 20 MiB and 250 pages per file. Up to five PDFs per session. Files and vectors stay in this app session; selected excerpts are sent to Gemini only when you generate an answer. Do not upload confidential documents unless approved.")
    for level, message in st.session_state.pop("upload_messages", []):
        getattr(st, level)(message)
    files = st.file_uploader("Select PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Index selected PDFs", type="primary", disabled=not files):
        messages = []
        for file in files or []:
            if file.size > MAX_BYTES:
                messages.append(("error", f"{file.name}: larger than 20 MiB."))
                continue
            data = file.getvalue()
            pid = pdf_id(data)
            if pid in get_uploads():
                messages.append(("info", f"{file.name}: already indexed."))
                continue
            if len(get_uploads()) >= 5:
                messages.append(("warning", "Session limit reached. Remove a PDF to add another."))
                break
            try:
                with st.spinner(f"Indexing {file.name}…"):
                    store = index_pdf(data, file.name)
                get_uploads()[pid] = {"store":store,"name":file.name,"data":data}
                messages.append(("success", f"{file.name}: indexed {len(store.metadata)} chunks."))
                reset_run()
            except ValueError as exc:
                messages.append(("error", f"{file.name}: {exc}"))
            except Exception:
                messages.append(("error", f"{file.name}: indexing failed. Check the PDF and embedding model installation."))
        st.session_state.upload_messages = messages
        st.rerun()
    for pid, item in list(get_uploads().items()):
        left, right = st.columns([4,1])
        left.write(f"{item['name']} · {len(item['store'].metadata)} chunks")
        if right.button("Remove", key=f"remove_{pid}"):
            del get_uploads()[pid]
            reset_run()
            st.rerun()
    if get_uploads() and st.button("Clear all uploaded PDFs"):
        get_uploads().clear()
        reset_run()
        st.rerun()

with library_tab:
    st.subheader("Indexed paper library")
    papers = []
    if corpus_available:
        try:
            catalog = METADATA_DIR / "papers.json"
            papers = indexed_papers(FAISS_FILE.stat().st_mtime_ns, METADATA_FILE.stat().st_mtime_ns, catalog.stat().st_mtime_ns if catalog.is_file() else 0)
        except Exception:
            st.error("Could not read the local indexed metadata.")
    papers = papers + [p for item in get_uploads().values() for p in paper_library(item["store"].metadata)]
    if not papers:
        st.info("No indexed papers available.")
    else:
        left, right = st.columns([3,1])
        term = left.text_input("Search by title, author or ID")
        years = sorted({str(p["year"]) for p in papers if p.get("year")}, reverse=True)
        year = right.selectbox("Year", ["All years"] + years)
        filtered = [p for p in papers if term.casefold() in f"{p['title']} {p['paper_id']} {p['authors']}".casefold()
                    and (year == "All years" or str(p["year"]) == year)]
        st.caption(f"{len(filtered)} of {len(papers)} indexed papers")
        count = max(1, (len(filtered) + 11) // 12)
        page = st.selectbox("Results page", list(range(1,count+1)), key=f"library_page_{term}_{year}")
        for paper in filtered[(page-1)*12:page*12]:
            with st.container(border=True):
                st.markdown(f"**{escape(str(paper['title']))}**")
                authors = paper.get("authors") or []
                st.caption((", ".join(authors) if isinstance(authors,list) else str(authors)) or "Authors not available")
                st.caption(f"{paper.get('year') or 'Year unknown'} · {paper['chunks']} chunks · {paper['paper_id']}")
                if url := arxiv_link(paper):
                    st.link_button("View paper", url)

with eval_tab:
    st.subheader("Baseline retrieval evaluation")
    path = ROOT / "evaluation" / "evaluation_results.json"
    summary_path = ROOT / "evaluation" / "summary.json"
    path = path if path.is_file() else summary_path
    if not path.is_file():
        st.info("Run python src/evaluate_rag.py --mode evaluate with the local corpus.")
    else:
        try:
            report = json.loads(path.read_text(encoding="utf-8-sig"))
            scores = report.get("macro_average", {})
            st.caption(f"{report.get('questions_scored',0)} of {report.get('questions_total',0)} labeled questions · historical baseline")
            cols = st.columns(4)
            for col, key, name in zip(cols,("precision@5","recall@5","mrr@5","hit_rate@5"),
                                      ("Precision@5","Pooled recall@5","MRR@5","Hit rate@5")):
                value = scores.get(key)
                col.metric(name, f"{value:.2f}" if value is not None else "—")
            rows = [{"Metric":m.replace("_"," ").title(), "Top 5":scores.get(f"{m}@5"),
                     "Top 10":scores.get(f"{m}@10")} for m in ("precision","recall","mrr","hit_rate")]
            if dark:
                st.dataframe(rows, hide_index=True, use_container_width=True)
            else:
                # Streamlit's interactive dataframe is canvas-rendered and inherits
                # the native dark theme. Use an accessible static table in light mode.
                def metric_text(value):
                    return "—" if value is None else f"{float(value):.2f}"
                labels = {"Precision":"Precision", "Recall":"Pooled recall",
                          "Mrr":"MRR", "Hit Rate":"Hit rate"}
                cells = "".join(
                    f"<tr><td>{escape(labels.get(row['Metric'], row['Metric']))}</td>"
                    f"<td>{escape(metric_text(row['Top 5']))}</td>"
                    f"<td>{escape(metric_text(row['Top 10']))}</td></tr>"
                    for row in rows
                )
                st.markdown(
                    '<div class="rl-table-wrap"><table class="rl-eval-table" '
                    'aria-label="Retrieval evaluation metrics">'
                    '<thead><tr><th scope="col">Metric</th><th scope="col">Top 5</th>'
                    '<th scope="col">Top 10</th></tr></thead>'
                    f'<tbody>{cells}</tbody></table></div>',
                    unsafe_allow_html=True,
                )
            st.warning("Preliminary results on 10 questions. Relevance labels came from candidate inspection; recall is pooled, not proven corpus-wide recall. These metrics do not measure answer accuracy.")
            st.caption(f"Recorded: {report.get('timestamp_utc','Unknown')}")
        except (OSError, ValueError, TypeError):
            st.error("Evaluation report could not be read.")
