"""Document upload routes."""

import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.config import get_settings
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.ingestion.pipeline import ingest_file
from app.retrieval.vectorstore import PineconeVectorStore

router = APIRouter(prefix="/documents", tags=["documents"])


def _validate_upload(file: UploadFile, file_size: int) -> None:
    """Validate uploaded file metadata and size.

    Args:
        file: Uploaded file object.
        file_size: Uploaded file size in bytes.

    Raises:
        HTTPException: If the upload is invalid.
    """

    settings = get_settings()
    extension = Path(file.filename or "").suffix.lower()
    max_size_bytes = settings.max_upload_size_mb * 1024 * 1024

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type. Supported types: {supported}",
        )

    if file_size > max_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File must be {settings.max_upload_size_mb} MB or smaller.",
        )


@router.post("/upload")
def upload_document(
    user_id: str = Form(...),
    file: UploadFile = File(...),
) -> dict[str, int | str]:
    """Upload and ingest a document for one user.

    Args:
        user_id: User namespace used to isolate vectors.
        file: Uploaded PDF, DOCX, TXT, or Markdown file.

    Raises:
        HTTPException: If validation or ingestion fails.

    Returns:
        dict[str, int | str]: Upload status and number of chunks ingested.
    """

    suffix = Path(file.filename or "").suffix.lower()

    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_path = Path(temp_file.name)

    try:
        file_size = temp_path.stat().st_size
        _validate_upload(file, file_size)
        result = ingest_file(
            temp_path,
            user_id=user_id,
            source_name=file.filename,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed.",
        ) from exc
    finally:
        temp_path.unlink(missing_ok=True)
        file.file.close()

    return {
        "status": "ok",
        "filename": result.source,
        "doc_id": result.doc_id,
        "chunks_ingested": result.chunk_count,
    }


@router.delete("/{doc_id}")
def delete_document(doc_id: str, user_id: str) -> dict[str, str]:
    """Delete one document from a user's namespace.

    Args:
        doc_id: Document identifier to delete.
        user_id: User namespace containing the document.

    Returns:
        dict[str, str]: Deletion status.
    """

    try:
        PineconeVectorStore().delete_document(namespace=user_id, doc_id=doc_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document deletion failed.",
        ) from exc

    return {"status": "ok", "doc_id": doc_id}
