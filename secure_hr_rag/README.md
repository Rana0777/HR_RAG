# Secure HR RAG

Role-aware, privacy-preserving HR Retrieval-Augmented Generation service.

## Project Structure

```text
secure_hr_rag/
├── app/
│   ├── main.py          # FastAPI application entrypoint
│   ├── api/             # HTTP route handlers
│   ├── core/            # Settings, logging, and core config
│   ├── ingestion/       # Document loading, chunking, and indexing
│   ├── retrieval/       # Vector/hybrid search and reranking
│   ├── security/        # Auth, RBAC, PII redaction, and guardrails
│   ├── rag/             # Prompt assembly and LLM orchestration
│   ├── services/        # Business logic layer
│   ├── database/        # Persistence models and session management
│   └── schemas/         # Pydantic request/response schemas
├── frontend/            # UI assets and client app
├── data/                # Local datasets and storage
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── security/
│   └── evaluation/
├── scripts/             # Utility and maintenance scripts
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
├── README.md
└── pyproject.toml
```

## Quick Start

1. Copy `.env.example` to `.env` and fill in your API keys.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the development server:
   ```bash
   uvicorn app.main:app --reload
   ```
4. In another terminal, run the chat UI:
   ```bash
   streamlit run frontend/app.py
   ```

## Deployment Notes

- The API needs an indexed handbook at `data/vector_store/` and `OPENAI_API_KEY`.
  The handbook and vector index are intentionally excluded from Git and Docker build
  contexts. Mount approved deployment data at `/app/data` in the API container.
- Deploy the Streamlit UI separately and set `RAG_API_URL` to the deployed API's
  `/chat` endpoint. The default `http://localhost:8000/chat` is for local development.
- The chat endpoint currently has no user authentication. Use it only with general
  handbook policies; do not index private employee records or role-restricted documents.
- Keep `.env` out of Git and container images. Set API keys in the hosting platform's
  secret manager.
