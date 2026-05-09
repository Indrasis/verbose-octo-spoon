"""Health-check routes for the backend API."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> dict[str, str]:
    """Return the API health status.

    Returns:
        dict[str, str]: A simple status payload.
    """

    return {"status": "ok"}
