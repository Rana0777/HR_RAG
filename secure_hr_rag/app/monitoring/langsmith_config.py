"""Load and validate LangSmith tracing settings from the project environment."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def configure_langsmith() -> bool:
    """Load project .env and enable tracing when a LangSmith key is available.

    Returns True when tracing is enabled. Existing process environment values
    take precedence over values in .env.
    """
    project_root = Path(__file__).resolve().parents[2]
    load_dotenv(project_root / ".env", override=False)

    os.environ.setdefault("LANGSMITH_PROJECT", "secure-hr-rag")
    requested = os.getenv("LANGSMITH_TRACING", "true").strip().lower() in {
        "1", "true", "yes", "on"
    }
    enabled = requested and bool(os.getenv("LANGSMITH_API_KEY", "").strip())
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    return enabled


def get_agent_trace_metadata() -> dict[str, str]:
    """Return requested agent identity fields as trace metadata."""
    return {
        "agent_id": os.getenv("LANGSMITH_AGENT_ID", "default"),
        "environment": os.getenv("LANGSMITH_AGENT_ENVIRONMENT", "production"),
    }


LANGSMITH_TRACING_ENABLED = configure_langsmith()
