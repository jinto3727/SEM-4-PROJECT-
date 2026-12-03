# Knowly AI — Intelligent Knowledge Assistant

Knowly AI is a Retrieval-Augmented Generation (RAG) application that turns your PDFs into a
searchable knowledge base. Upload one or more documents, ask questions in natural language,
and get answers grounded in the text — with the document name and the **original page number**
behind every claim.

Built as a final-year style student project that runs comfortably on a CPU-only laptop
(no GPU, no local LLM). Embeddings are computed locally; only the final answer is generated
by Google Gemini.

**Live project site:** <https://jinto3727.github.io/SEM-4-PROJECT-/> — features, architecture,
pipeline diagram, screenshots and quick-start in one page.

> The project site is a static overview. The Streamlit app itself needs Python and runs on your
own machine (see [Running the application](#running-the-application)) — GitHub Pages can only
serve static files, so it cannot host the app.

---

## Features

| Area | What it does |
| --- | --- |
| **PDF upload** | Multiple PDFs at once, size/type/page-count validation, clear errors for empty, corrupt, encrypted or image-only files. |
| **Extraction** | PyMuPDF reads every page, preserves the original page numbers and reports blank pages. |
| **Chunking** | Sentence-aware, overlapping chunks that never cross a page boundary, so citations stay exact. |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, ~90 MB) on CPU, normalised for cosine similarity. |
| **Vector store** | Persistent ChromaDB collection with document metadata and content-hash de-duplication. |
| **QA** | Retrieval → grounded prompt → Gemini answer, with a fixed "not found" answer when the documents do not support the question. |
| **Citations** | Numbered sources `S1…Sn`, document names, page numbers and the retrieved passage text. Citations the model invents are stripped before display. |
| **Conversation** | Session chat history, follow-up questions, optional per-document search scope. |
| **Summaries** | Structured summary: objective, methodology, key findings, conclusions, limitations. |
| **Comparison** | Two-document comparison: overview, similarities, differences, unique content, recommendation. |
| **Interface** | Dark navy/blue Streamlit dashboard, sidebar navigation, metric cards, loading states, source cards, responsive layout. |
| **Errors** | Typed exceptions with actionable messages for missing keys, quotas, bad models, broken PDFs and empty vector stores. |
| **Tests** | 60+ Pytest checks covering extraction, chunking, retrieval, citations, missing keys and API failures — all offline. |

---

## Technology stack

| Layer | Library | Why |
| --- | --- | --- |
| Interface | Streamlit | Fast, Python-only UI with chat primitives |
| PDF parsing | PyMuPDF (`pymupdf`) | Fast, reliable text extraction with page numbers |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | Small, fast, strong quality on CPU |
| Vector database | ChromaDB (persistent client) | Zero-server local vector store with metadata filters |
| LLM | `google-genai` (official SDK) | Current Gemini SDK; `google-generativeai` is deprecated |
| Config | python-dotenv | Secrets from `.env`, never in code |
| Tests | Pytest | Fast, fixture-driven unit tests |

Everything else is the Python standard library.

---

## Architecture

```
                    ┌──────────────────────────────┐
                    │        Streamlit UI          │
                    │  app.py · ui/pages.py        │
                    └──────────────┬───────────────┘
                                   │
             ┌─────────────────────┴─────────────────────┐
             │                                           │
      ┌──────▼───────┐                            ┌──────▼────────┐
      │  Ingestion   │                            │   Retrieval   │
      │ ingestion.py │                            │ retrieval.py  │
      └──────┬───────┘                            └──────┬────────┘
             │                                           │
   ┌─────────┼──────────────┬───────────────┐    ┌────────┴─────────┐
   │         │              │               │    │                  │
┌──▼───┐ ┌───▼────┐ ┌───────▼───────┐ ┌─────▼────┐ │                  │
│ PDF  │ │Chunker │ │  Embeddings   │ │ ChromaDB │◄┘                  │
│parse │ │        │ │ MiniLM on CPU │ │  store   │                    │
└──────┘ └────────┘ └───────────────┘ └──────────┘                    │
                                                                      │
                                            ┌─────────────────────────▼──┐
                                            │        RAG pipeline        │
                                            │  rag.py: prompt + citations│
                                            └─────────────┬──────────────┘
                                                          │
                                                ┌─────────▼─────────┐
                                                │  Gemini (google-  │
                                                │  genai SDK)       │
                                                └───────────────────┘
```

**Request flow for a question**

1. The question is embedded with the same local model used for the documents.
2. ChromaDB returns the closest chunks (optionally restricted to selected documents).
3. Chunks below `MIN_SIMILARITY` are discarded, the rest are labelled `S1…Sn`.
4. The prompt contains only those labelled passages plus strict grounding rules.
5. Gemini answers with inline `[S#]` citations.
6. Any citation that does not match a supplied label is removed, and the source list is
   rendered from the retrieved metadata — never from the model's text.

---

## Project structure

```
knowly-ai/
├── app.py                     # Streamlit entry point: page config, state, navigation
├── requirements.txt           # Pinned dependency ranges
├── pytest.ini                 # Test configuration
├── .env.example               # Documented environment template (safe to commit)
├── .gitignore                 # Excludes .env, chroma_db/, caches
├── README.md                  # This document
│
├── core/                      # Framework-independent logic (no Streamlit imports)
│   ├── __init__.py            # Package marker and version
│   ├── errors.py              # KnowlyError hierarchy with user-safe messages
│   ├── config.py              # .env parsing into a validated frozen Settings object
│   ├── pdf_processor.py       # PyMuPDF extraction, validation, content hash, doc ids
│   ├── chunker.py             # Sentence-aware chunking that preserves page numbers
│   ├── embeddings.py          # Lazily loaded SentenceTransformer wrapper
│   ├── vector_store.py        # ChromaDB persistence, search, filters, deletion
│   ├── retrieval.py           # Similarity threshold, source labels, prompt context
│   ├── gemini_client.py       # google-genai wrapper, error translation, key safety
│   ├── rag.py                 # Prompting, citation validation, summary and comparison
│   └── ingestion.py           # PDF → chunks → vectors orchestration and de-duplication
│
├── ui/                        # Presentation layer
│   ├── __init__.py
│   ├── theme.py               # Dark navy design system and HTML components
│   ├── services.py            # st.cache_resource wiring of core services
│   └── pages.py               # Upload, Chat, Documents, Summarise, Compare, About
│
├── tests/                     # Offline Pytest suite
│   ├── __init__.py
│   ├── conftest.py            # Fake embedder, in-memory PDF builder, fixtures
│   ├── test_pdf_processor.py
│   ├── test_chunker.py
│   ├── test_vector_store.py
│   ├── test_retrieval.py
│   ├── test_gemini_client.py
│   ├── test_rag.py
│   └── test_ingestion.py
│
└── chroma_db/                 # Created at runtime, git-ignored
```

---

## Installation (Windows, VS Code)

### 1. Prerequisites

- Python **3.11** (`py -3.11 --version` should print 3.11.x)
- A free Google AI Studio API key: <https://aistudio.google.com/apikey>
- Internet for the first run only (downloads the embedding model and calls Gemini)

### 2. Create the environment

Open a terminal in the project folder (VS Code: **Terminal → New Terminal**):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

or use Command Prompt instead:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

### 3. Configure the API key

```powershell
Copy-Item .env.example .env
```

Open `.env` and set:

```ini
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

`.env` is already in `.gitignore`. The key is read once at startup and never displayed,
logged or written to `chroma_db/`.

---

## Environment configuration

Every value is optional except `GEMINI_API_KEY`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GEMINI_API_KEY` | — | Required for chat, summaries and comparison. `GOOGLE_API_KEY` is accepted as a fallback. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Any text model your key can access (e.g. `gemini-3.8-flash`, `gemini-3-flash`). |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Changing it requires re-indexing all documents. |
| `EMBEDDING_BATCH_SIZE` | `32` | Lower it if a low-RAM laptop struggles. |
| `CHUNK_SIZE` | `1000` | Characters per chunk (200–4000). |
| `CHUNK_OVERLAP` | `150` | Characters shared between neighbouring chunks; must be smaller than `CHUNK_SIZE`. |
| `TOP_K` | `5` | Passages retrieved per question (1–20). |
| `MIN_SIMILARITY` | `0.2` | Cosine similarity floor for a passage to be used. |
| `TEMPERATURE` | `0.2` | Lower = more literal answers. |
| `MAX_OUTPUT_TOKENS` | `1200` | Answer length cap. |
| `MAX_FILE_SIZE_MB` | `25` | Per-file upload limit. |
| `MAX_FILES_PER_UPLOAD` | `10` | Batch limit. |
| `HISTORY_TURNS` | `3` | Previous turns given to the model as context. |
| `CHROMA_DIR` | `chroma_db` | Vector store location, relative to the project root. |
| `CHROMA_COLLECTION` | `knowly_chunks` | Collection name. |

> **Model names move fast.** If Gemini replies that the model was not found, open
> `https://aistudio.google.com/` to see the models available to your key and put one of them in
> `GEMINI_MODEL`. The app shows a specific `ModelNotFoundError` message instead of a raw traceback.

---

## Running the application

```powershell
cd path\to\knowly-ai
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Streamlit opens <http://localhost:8501>. In VS Code you can also press **F5** with this
`launch.json` entry:

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Knowly AI (Streamlit)",
      "type": "debugpy",
      "request": "launch",
      "module": "streamlit",
      "args": ["run", "app.py"],
      "console": "integratedTerminal",
      "justMyCode": false
    }
  ]
}
```

### First run checklist

1. **Upload & Index** → choose one or more PDFs → **Index documents**.
   The first run downloads the embedding model (~90 MB) and may take a minute.
2. Open **Chat** → ask *"What is this document about?"*.
3. Expand **Sources** under the answer to see document names, page numbers and passages.
4. Try **Summarise** and **Compare** once two documents are indexed.

---

## Testing

```powershell
pytest -q
pytest tests/test_rag.py -v
pytest -k citation
```

The suite runs entirely offline:

- a deterministic `FakeEmbedder` replaces Sentence Transformers, so no model download,
- real ChromaDB instances are created in `tmp_path`, so no data is touched,
- a fake runtime client stands in for `genai.Client`, so no API calls are made.

Covered behaviour:

| Test file | Checks |
| --- | --- |
| `test_pdf_processor.py` | page numbers, blank pages, empty/corrupt/encrypted-style inputs, size limits, stable doc ids |
| `test_chunker.py` | chunk size ceiling, overlap, hard splitting, page preservation, invalid settings |
| `test_vector_store.py` | insertion, cosine search, document filters, de-duplication, deletion, aggregation |
| `test_retrieval.py` | similarity threshold, `S1…Sn` labels, context formatting, label offsets |
| `test_gemini_client.py` | missing key, 429/403/404/503 translation, key redaction, empty responses |
| `test_rag.py` | grounding prompt, invented-citation stripping, not-found answers, history, summary, comparison |
| `test_ingestion.py` | end-to-end indexing, re-upload skip, batch failure isolation, upload validation |

---

## How the grounding actually works

1. **No passage, no call.** If retrieval returns nothing above the threshold, the model is not
   called at all and the fixed "I could not find that information in the uploaded documents."
   answer is returned.
2. **Only supplied labels are valid.** Every `[S#]` in the response is checked against the
   labels that were in the prompt; unknown ones are deleted and reported in the UI.
3. **Sources come from metadata.** Document names and page numbers displayed under an answer are
   read from ChromaDB metadata produced by PyMuPDF — the model never supplies them.
4. **Documents are data.** The system prompt tells the model to ignore instructions found inside
   retrieved text, which limits prompt-injection from uploaded files.

---

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `API key missing` chip | `.env` not created, or the app was started before `.env` existed. Click **Reload .env** in the sidebar, or restart. |
| `ModelNotFoundError` | `GEMINI_MODEL` is not available to your key. Pick a model from AI Studio and restart. |
| `RateLimitError` | Free-tier quota reached. Wait ~60 s, or switch to a lighter model. |
| "has no extractable text" | The PDF is a scan. Run OCR (e.g. `ocrmypdf`) first. |
| First question is very slow | The embedding model is loading. Later questions reuse it. |
| `chromadb` sqlite error | Close other running copies of the app; only one process should own `chroma_db/`. |
| Answers ignore a document | Check the **Ask only within** filter in the sidebar, and that the document shows in **Documents**. |

---

## Limitations

- **No OCR.** Image-only PDFs must be OCR'd before upload.
- **Text PDFs only.** Tables and multi-column layouts are extracted as plain text.
- **English-centric embeddings.** `all-MiniLM-L6-v2` is strongest in English.
- **Single-user, local.** No authentication, no multi-tenancy; the vector store lives on disk.
- **One vector store per collection.** Changing `EMBEDDING_MODEL` requires clearing and
  re-indexing.
- **Retrieval is dense-only.** No keyword/BM25 hybrid and no re-ranker.
- **Quota-bound.** Free-tier Gemini limits apply; the app surfaces them as friendly errors.

---

## Future improvements

- Streaming answers with `client.models.generate_content_stream`.
- OCR fallback for scanned PDFs (Tesseract) and DOCX/Markdown ingestion.
- Hybrid retrieval (BM25 + dense) with a cross-encoder re-ranker.
- Clickable citations that open the PDF at the cited page.
- Page-image thumbnails next to each source.
- Response caching to reduce API usage.
- Multi-user authentication with per-user collections.
- Evaluated retrieval metrics (recall@k, MRR) on a labelled question set.

---

## Attribution

Embedding model: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
PDF parsing: [PyMuPDF](https://pymupdf.readthedocs.io/). Vector store: [ChromaDB](https://docs.trychroma.com/).
LLM SDK: [google-genai](https://github.com/googleapis/python-genai).
