# AskMyDocs

AskMyDocs is a personalized RAG assistant. Users upload PDF, DOCX, TXT, or Markdown files, then chat with an AI assistant that retrieves relevant document chunks, cites sources, remembers prior turns, and can route to tools such as document search, web search, calculator, and document summarization.

## Demo

Demo GIF placeholder:

```text
docs/demo.gif
```

Screenshot placeholder:

```text
docs/screenshot.png
```

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit frontend]
    UI --> API[FastAPI backend]
    API --> ING[Ingestion pipeline]
    ING --> LOAD[PDF/DOCX/TXT/MD loaders]
    LOAD --> CHUNK[Recursive chunker]
    CHUNK --> EMB[Embedding model]
    EMB --> PC[Pinecone namespace]
    API --> AGENT[RAG tool router]
    AGENT --> RET[Document retriever]
    RET --> PC
    AGENT --> CALC[Calculator]
    AGENT --> WEB[Web search]
    AGENT --> SUM[Document summarizer]
    AGENT --> LLM[OpenAI chat model]
    API --> MEM[Summary-buffer memory]
```

## Features

- FastAPI backend with `/health`, upload, chat, and conversation endpoints
- Pinecone namespaces for user-level vector isolation
- OpenAI embeddings by default, with a Hugging Face embedding fallback
- Streaming chat over Server-Sent Events
- Source citations with filename, page, chunk id, score, and chunk text
- Summary-buffer conversation memory
- Tool traces for agent actions
- Streamlit UI for upload, chat, citations, tools, and reset
- RAGAS evaluation script
- Dockerfile and GitHub Actions CI

## Project Structure

```text
askmydocs/
|-- backend/
|   |-- app/
|   |   |-- agents/
|   |   |-- api/
|   |   |-- ingestion/
|   |   |-- retrieval/
|   |   `-- utils/
|   |-- eval/
|   |-- tests/
|   |-- .env.example
|   |-- Dockerfile
|   |-- pyproject.toml
|   `-- requirements.txt
|-- frontend/
|   |-- .streamlit/
|   |-- .env.example
|   |-- pyproject.toml
|   |-- requirements.txt
|   `-- streamlit_app.py
|-- sample_docs/
|-- .github/workflows/ci.yml
|-- docker-compose.yml
`-- README.md
```

## Environment Variables

Backend:

| Name | Required | Default | Notes |
| --- | --- | --- | --- |
| `OPENAI_API_KEY` | Yes | empty | Required for OpenAI chat and embeddings |
| `PINECONE_API_KEY` | Yes | empty | Required for vector storage |
| `TAVILY_API_KEY` | No | empty | Enables Tavily web search; DuckDuckGo fallback is used otherwise |
| `PINECONE_INDEX_NAME` | Yes | `askmydocs` | Pinecone index name |
| `PINECONE_ENV` | No | empty | Kept for provider compatibility |
| `LLM_PROVIDER` | Yes | `openai` | Currently `openai` |
| `LLM_MODEL` | Yes | `gpt-4o-mini` | Use `gpt-4o` for production-quality answers |
| `EMBEDDING_PROVIDER` | Yes | `openai` | `openai`, `huggingface`, `hf`, or `sentence-transformers` |
| `LOG_LEVEL` | No | `INFO` | Backend logging level |
| `CHUNK_SIZE` | No | `1000` | Text splitter chunk size |
| `CHUNK_OVERLAP` | No | `150` | Text splitter overlap |
| `MAX_UPLOAD_SIZE_MB` | No | `20` | Upload cap |
| `ENABLE_RERANKING` | No | `false` | Enables cross-encoder reranking |
| `MAX_HISTORY_MESSAGES` | No | `12` | Recent messages kept verbatim |
| `MIN_RETRIEVAL_SCORE` | No | `0.15` | Threshold for web fallback |

Frontend:

| Name | Required | Default | Notes |
| --- | --- | --- | --- |
| `BACKEND_URL` | Yes | `http://localhost:8000` | FastAPI backend URL |

## Local Setup

Install Python 3.11 or newer first.

Backend:

```powershell
cd askmydocs\backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

Health check:

```powershell
curl http://localhost:8000/health
```

Frontend:

```powershell
cd askmydocs\frontend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run streamlit_app.py
```

## Pinecone Setup

Create a serverless Pinecone index before ingestion.

- OpenAI `text-embedding-3-small`: dimension `1536`
- Hugging Face `sentence-transformers/all-MiniLM-L6-v2`: dimension `384`
- Metric: cosine

Set `PINECONE_INDEX_NAME` to the index name.

## CLI Usage

Ingest a document:

```powershell
cd askmydocs\backend
python -m app.ingestion.pipeline ..\sample_docs\example.pdf --user demo
```

Query retrieval:

```powershell
python -m app.retrieval.retriever "What is this document about?" --user demo --k 4
```

## API Usage

Upload:

```powershell
curl -X POST http://localhost:8000/documents/upload `
  -F "user_id=demo" `
  -F "file=@..\sample_docs\example.pdf"
```

Chat:

```powershell
curl -N -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"user_id\":\"demo\",\"conversation_id\":\"demo-chat\",\"message\":\"What is this document about?\"}"
```

Inspect memory:

```powershell
curl http://localhost:8000/conversations/demo-chat
```

Clear memory:

```powershell
curl -X DELETE http://localhost:8000/conversations/demo-chat
```

## Evaluation

Fill in `backend/eval/eval_dataset.json` with 20 real question and gold-answer pairs from your sample documents. The starter file contains placeholder questions; replace every `ground_truth` value before running.

Run:

```powershell
cd askmydocs\backend
python -m eval.run_eval --dataset eval/eval_dataset.json --user demo --k 4
```

Metrics:

| Metric | Purpose |
| --- | --- |
| `faithfulness` | Checks whether the answer is supported by retrieved context |
| `answer_relevancy` | Checks whether the answer addresses the question |
| `context_precision` | Checks whether retrieved contexts are useful |

Results table placeholder:

| Dataset | Faithfulness | Answer Relevancy | Context Precision |
| --- | ---: | ---: | ---: |
| sample_docs v1 | TBD | TBD | TBD |

## Docker

Build the backend image:

```powershell
cd askmydocs\backend
docker build -t askmydocs-backend .
```

Run:

```powershell
docker run --env-file .env -p 8000:8000 askmydocs-backend
```

## Deployment

Recommended low-config path:

1. Deploy backend to Render as a Docker web service.
2. Deploy frontend to Streamlit Community Cloud.
3. Set `BACKEND_URL` in Streamlit secrets to the Render backend URL.

### Render Backend

1. Push this repository to GitHub.
2. In Render, create a new Web Service.
3. Select Docker runtime.
4. Set root directory to `askmydocs/backend` if Render asks for one.
5. Add backend environment variables from `backend/.env.example`.
6. Deploy.
7. Confirm `https://your-render-url/health` returns `{"status":"ok"}`.

### Streamlit Frontend

1. Create a Streamlit Community Cloud app from the GitHub repo.
2. Set app file path to `askmydocs/frontend/streamlit_app.py`.
3. Add secret:

```toml
BACKEND_URL = "https://your-render-url"
```

4. Deploy and test upload -> ask -> cited answer.

## CI

GitHub Actions runs:

- `ruff check`
- `black --check`
- `pytest`
- frontend lint and format checks

Workflow file:

```text
.github/workflows/ci.yml
```

## Limitations & Future Work

- In-memory conversation state is lost on backend restart.
- Document list in the UI is session-local; a production version should list documents from persistent metadata storage.
- Pinecone stores chunk text in metadata for simplicity; large-scale production systems should store full text separately.
- The web-search fallback is intentionally simple.
- Authentication is not implemented yet; add Supabase or Clerk before public multi-user use.
- Upload scanning, rate limits, and abuse prevention should be added before production.
- Next.js would be a stronger frontend for a polished public portfolio app after the Streamlit MVP is proven.
