"""Entrypoint shim preserving `uvicorn api:app` compatibility."""
from backend.api.app import app

__all__ = ["app"]
