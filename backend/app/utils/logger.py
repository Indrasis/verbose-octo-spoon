"""Logging helpers for AskMyDocs."""

import logging

from app.config import get_settings


def configure_logging() -> None:
    """Configure process-wide logging for the backend."""

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
