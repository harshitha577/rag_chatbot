# Agentic Multimodal RAG Chatbot

A conversational Retrieval-Augmented Generation (RAG) chatbot powered by **LangGraph**, **ChromaDB**, and **Streamlit**. It answers questions from your own documents (PDF / DOCX / XLSX / CSV / TXT), maintains multi-session memory, and falls back to real-time web search when the corpus can't answer.

---

## Tech stack

| Category | Technology |
|---|---|
| **Agentic pipeline** | [LangGraph](https://github.com/langchain-ai/langgraph) — stateful graph with conditional routing and retry loops |
| **LLM** | OpenAI `gpt-4o-mini` — generation, relevance grading, query rephrasing |
| **Embeddings** | OpenAI `text-embedding-3-small` |
| **Voice** | OpenAI Whisper (`whisper-1`) — speech-to-text via Streamlit audio recorder |
| **Vector store** | [ChromaDB](https://www.trychroma.com/) + `langchain-chroma` — persistent on-disk collection |
| **LLM abstractions** | LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-openai`) |
| **Text splitting** | `langchain-text-splitters` — `RecursiveCharacterTextSplitter` |
| **Document loaders** | `pypdf` (PDF), `docx2txt` (Word), `openpyxl` + `unstructured` (Excel), built-in (CSV, TXT) |
| **Short-term memory** | `langgraph-checkpoint-sqlite` — per-session `SqliteSaver` checkpointer |
| **Long-term memory** | SQLite — per-user rolling summary, updated by LLM at session end |
| **Auth** | SQLite + `bcrypt` — registration and login |
| **Web search** | [ddgs](https://github.com/deedy5/ddgs) — DuckDuckGo, no API key required |
| **UI** | [Streamlit](https://streamlit.io/) — multi-turn chat, file upload, voice input |
| **Config** | `pydantic-settings` + `python-dotenv` — env-backed settings |
| **Retry** | `tenacity` — exponential backoff on LLM calls |
| **Observability** | [LangSmith](https://smith.langchain.com/) — optional tracing (latency, tokens, full run traces) |

---

## Features

| Feature | Implementation |
|---|---|
| Multimodal document ingestion | PDF, DOCX, DOC, XLSX, XLS, CSV, TXT, MD |
| Upload via UI | Drag-and-drop upload panel in the sidebar; indexed instantly |
| Agentic RAG pipeline | LangGraph with relevance grading, adaptive query retry, web fallback |
| Source citations | Retrieved chunks shown alongside every answer, labelled corpus or web |
| Web search fallback | DuckDuckGo — triggered when corpus can't answer (no API key required) |
| Chat UI | Streamlit — ChatGPT-style, multi-turn |
| Voice input | Streamlit audio recorder → OpenAI Whisper |
| Session (short-term) memory | LangGraph `SqliteSaver` checkpointer |
| Long-term memory | Per-user rolling summary persisted in SQLite |
| Login / registration | SQLite + bcrypt (demo-grade) |
| Observability | LangSmith tracing — latency, token usage, full trace per run |

---

## Quickstart

### 1. Clone and install

```bash
git clone <your-repo-url> rag_chatbot
cd rag_chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Open .env and set:
#   OPENAI_API_KEY=sk-...
```

### 3. Add your documents

Drop your files into the appropriate `data_source/` subfolder:

```
data_source/
├── csv/      → CSV spreadsheets
├── doc/      → Word documents (.docx / .doc)
├── other/    → any other text files
├── pdf/      → PDF files
└── txt/      → plain text files
```

Sample documents (TechNova Inc. company overview, FAQ, pricing) are included for immediate testing.

> **Tip:** You can also upload documents directly from the sidebar while the app is running — no CLI step needed. Uploaded files are indexed and queryable in the same session.

### 4. Ingest documents

```bash
python demo.py ingest
# Add --rebuild to wipe and re-index from scratch:
# python demo.py ingest --rebuild
```

### 5. Launch the chat UI

```bash
python demo.py chat
# or directly:
streamlit run src/ui/app.py
```

Then open [http://localhost:8501](http://localhost:8501), register an account, and start chatting.

---

## Architecture

```
User (browser)
    │
    ▼
Streamlit UI  (src/ui/app.py)
    │  text input │ st.audio_input → Whisper API → text
    │
    ▼  login via SQLite + bcrypt
Auth Guard  (src/auth/)
    │
    ▼
LangGraph Pipeline  (src/agents/graph.py)
    │
    ├─ rephrase_query      Convert follow-ups to standalone queries
    ├─ fetch_docs          Retrieve top-k chunks from Chroma
    ├─ evaluate_docs       Grade each chunk for relevance
    │     ├─ relevant  ──▶ generate → END
    │     ├─ retries < 2 → tweak_question → fetch_docs  (retry loop)
    │     └─ retries ≥ 2 → web_search → generate / fallback → END
    │
    ├─ Short-term memory   SqliteSaver (vector_db/checkpoints.sqlite)
    └─ Long-term memory    Per-user summary in vector_db/app.sqlite
           │ loaded at session start → injected into generate prompt
           │ updated at session end via LLM summariser
    │
    ▼
Chroma (vector_db/)        Persistent vector store
```

### Design decisions

- **LangGraph** is used for the parts that genuinely need conditional routing: relevance grading, query retry logic, and the web-search fallback branch. Everything else (ingestion, auth, UI) is deterministic.
- **Corpus-first, web-fallback**: every question first attempts corpus retrieval. Only after two failed retry cycles does the pipeline fall back to DuckDuckGo — ensuring newly uploaded documents are always consulted before hitting the web.
- **Retrieval retry** refines the query up to 2 times before falling back to DuckDuckGo. This reduces "I don't know" responses on ambiguous phrasing.
- **Upload mid-session**: documents uploaded via the sidebar are indexed immediately. The graph is rebuilt after ingestion so the new chunks are queryable in the same session.
- **Short-term memory** is thread-scoped to `user_id:session_id` — two users never share state.
- **Long-term memory** is a rolling ~400-token summary updated at the end of each session. It's injected into the system prompt so the assistant can recall past facts.

---

## Project structure

```
rag_chatbot/
├── assets/              screenshots
├── data_source/         source documents by extension
│   ├── csv/ doc/ other/ pdf/ txt/
├── report/              project report + demo video
├── src/
│   ├── config/
│   │   ├── settings.py  all env-backed config (pydantic-settings)
│   │   └── llm.py       factories: get_llm(), get_embeddings(), get_vector_store()
│   ├── ingestion/
│   │   ├── loaders.py   dispatch loading by extension
│   │   ├── chunker.py   RecursiveCharacterTextSplitter
│   │   ├── vectorstore.py  persistent Chroma, idempotent upsert
│   │   └── pipeline.py  walk → load → chunk → embed → upsert
│   ├── agents/
│   │   ├── state.py     AgentState TypedDict
│   │   ├── prompts.py   all prompt templates
│   │   ├── nodes.py     pure node functions + Deps dataclass
│   │   ├── edges.py     routing functions
│   │   └── graph.py     build_graph() → compiled graph
│   ├── memory/
│   │   ├── checkpointer.py  SqliteSaver factory
│   │   └── long_term.py     load/update per-user summary
│   ├── search/
│   │   └── web_search.py    DuckDuckGo → list[Document]
│   ├── auth/
│   │   ├── auth.py      register(), login()
│   │   └── db.py        SQLite schema + connection
│   └── ui/
│       ├── app.py       Streamlit entrypoint
│       ├── components.py  login form, source expander
│       └── voice.py     audio → Whisper transcription
├── vector_db/           Chroma + SQLite persistence (gitignored)
├── .env.example
├── demo.py              CLI: ingest / chat
└── requirements.txt
```

---

## Configuration reference

All settings can be overridden in `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | OpenAI API key |
| `CHAT_MODEL` | `gpt-4o-mini` | LLM for generation + grading |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `WHISPER_MODEL` | `whisper-1` | Whisper STT model |
| `TOP_K` | `4` | Chunks retrieved per query |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `DATA_SOURCE_DIR` | `data_source` | Root of document folder |
| `VECTOR_DB_DIR` | `vector_db` | Chroma persistence path |
| `LANGSMITH_API_KEY` | *(optional)* | Enables LangSmith tracing when set |
| `LANGSMITH_PROJECT` | `rag-chatbot` | LangSmith project name |

---

## Limitations

- **Scanned PDFs** (image-only) are not supported — the system requires text-layer PDFs.
- **Auth** is demo-grade (no password reset, no rate limiting, no JWT).
- **Web search** uses DuckDuckGo snippets — not full page content.

---

## License

MIT — see [LICENSE](LICENSE).
