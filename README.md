<div align="center">

# HR Policy RAG Assistant

**Ask a question. Find the policy. See the source.**

A conversational HR handbook assistant built with Python, Streamlit, FastAPI, LangChain ,Langsmith and LangGraph.

[![Live demo](https://img.shields.io/badge/Live%20Demo-Open%20Chat-7357D8?style=for-the-badge)](https://hr-rag-streamlit.onrender.com)
[![API docs](https://img.shields.io/badge/API-Documentation-009688?style=for-the-badge)](https://hr-rag-xr4c.onrender.com/docs)

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Deployment-2496ED?logo=docker&logoColor=white)

</div>

## What does it do?

HR handbooks can be long. This assistant lets users ask questions in everyday language and get answers based on relevant handbook passages, with source sections and page references.

Try asking **“What does the handbook say about remote work?”**

## How it works

```mermaid
flowchart LR
    A[User] --> B[Streamlit]
    B -->|Question| C[FastAPI]
    C --> D[LangGraph workflow]
    D --> E[Retrieve relevant passages]
    E --> F[Generate answer]
    F -->|Answer and sources| B
```

The handbook is split into chunks and indexed using embeddings. When a question arrives, the assistant uses semantic search and keyword search to find relevant passages. It combines and reranks the results, then gives the selected context to the language model.

## What I built

- **Chat interface** with suggested questions, chat history and source references.
- **RAG pipeline** with PDF loading, chunking, embeddings and FAISS search.
- **Hybrid retrieval** combining semantic search and BM25 keyword search.
- **API and workflow** using FastAPI, Pydantic and LangGraph.
- **Tracing and deployment** with optional LangSmith tracing, Docker and Render.

## Run locally

You need Python 3.11 or newer and an OpenAI API key.

From the repository root in PowerShell

```powershell
cd secure_hr_rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. If the vector index is missing, place the handbook at `data/HR_RAG.pdf` and run

```powershell
python -m app.ingestion.embeddings
```

Start the backend in one terminal from `secure_hr_rag`

```powershell
python -m uvicorn app.main:app --reload
```

Start the frontend in a second terminal from the same folder, with the virtual environment activated

```powershell
python -m streamlit run frontend/app.py
```

Open [localhost:8501](http://localhost:8501). The API documentation is at [localhost:8000/docs](http://localhost:8000/docs).

## Explore the code

| File or folder | Purpose |
| --- | --- |
| [frontend/app.py](secure_hr_rag/frontend/app.py) | Chat interface |
| [app/main.py](secure_hr_rag/app/main.py) | FastAPI entry point |
| [app/api/chat.py](secure_hr_rag/app/api/chat.py) | Chat endpoint |
| [app/services/rag_service.py](secure_hr_rag/app/services/rag_service.py) | Runs the RAG workflow |
| [app/orchestration](secure_hr_rag/app/orchestration) | LangGraph workflow and state |
| [app/ingestion](secure_hr_rag/app/ingestion) | PDF processing and indexing |
| [app/retrieval](secure_hr_rag/app/retrieval) | Search, fusion and reranking |
| [app/rag](secure_hr_rag/app/rag) | Answer generation and prompts |

## Deployment

The live demo runs on Render. The API uses the included Dockerfile, and Streamlit runs as a separate web service. The frontend connects to the API through `RAG_API_URL`.

See the [setup and deployment guide](secure_hr_rag/README.md) for more details.

---

Built by **Yuvraj Singh** · [GitHub](https://github.com/Rana0777) · [LinkedIn](https://www.linkedin.com/in/yuvrajsingh857603)
