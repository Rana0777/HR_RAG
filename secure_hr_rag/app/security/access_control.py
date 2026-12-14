"""Small role-based authorization helpers for HR RAG operations."""

from __future__ import annotations

from enum import StrEnum
from typing import Any


class Role(StrEnum):
    EMPLOYEE = "employee"
    HR_ADMIN = "hr_admin"


class AccessDenied(PermissionError):
    """Raised when a role requests an operation it cannot perform."""


def authorize_question(role: Role | str) -> Role:
    """Validate that a known role may use the employee HR-policy Q&A flow."""
    try:
        return Role(role)
    except ValueError as exc:
        raise AccessDenied("Unknown role.") from exc


def authorize_document_management(role: Role | str) -> None:
    """Allow document upload/management to HR admins only."""
    if authorize_question(role) is not Role.HR_ADMIN:
        raise AccessDenied("Only HR Admin can manage HR documents.")


def filter_documents_for_role(documents: list[Any], role: Role | str) -> list[Any]:
    """Keep only general policy chunks for employees; admins may see all chunks.

    Documents without an ``access_level`` are treated as general HR policy.
    Apply this helper in the retrieval backend before returning context to the LLM.
    """
    active_role = authorize_question(role)
    if active_role is Role.HR_ADMIN:
        return list(documents)
    allowed = {"general", "employee"}
    return [
        doc for doc in documents
        if str((getattr(doc, "metadata", {}) or {}).get("access_level", "general")).lower()
        in allowed
    ]
