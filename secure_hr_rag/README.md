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

- The sample handbook and its FAISS index are included in this learning repository.
  Rebuild the index with `python -m app.ingestion.embeddings` after changing the PDF.
- On Render, create the API as a Docker web service with root directory `secure_hr_rag`.
  Set `OPENAI_API_KEY` in the Render dashboard. The container listens on Render's `PORT`.
- Create a second Python web service with root directory `secure_hr_rag`, build command
  `pip install -r requirements.txt`, and start command
  `streamlit run frontend/app.py --server.address 0.0.0.0 --server.port $PORT`.
  Set `RAG_API_URL` to the API service URL followed by `/chat`.
- Add LangSmith keys in the API service dashboard only if you want tracing. Never commit
  `.env` or API keys; use Render's environment variables for secrets.
- The chat endpoint currently has no user authentication. Use it only with general
  handbook policies; do not index private employee records or role-restricted documents.
- Render's default filesystem is temporary, but the handbook and vector index are part
  of this public demo repository and are copied into the API image.
