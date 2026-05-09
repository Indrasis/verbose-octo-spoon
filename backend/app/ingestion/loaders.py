"""Document loading utilities for supported upload formats."""

from pathlib import Path
from uuid import uuid4

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def _build_doc_id(file_path: Path, source_name: str | None = None) -> str:
    """Create a stable-enough document identifier for one ingestion run.

    Args:
        file_path: Path to the source file.
        source_name: Optional original filename to use for generated ids.

    Returns:
        str: A document identifier containing the filename stem and a short UUID.
    """

    stem = Path(source_name).stem if source_name else file_path.stem
    return f"{stem}-{uuid4().hex[:8]}"


def _base_metadata(
    file_path: Path,
    doc_id: str,
    source_name: str | None = None,
) -> dict[str, str]:
    """Create common metadata for loaded documents.

    Args:
        file_path: Path to the source file.
        doc_id: Unique document identifier for this ingestion run.
        source_name: Optional original filename to store in metadata.

    Returns:
        dict[str, str]: Metadata shared by all chunks from the source file.
    """

    return {"source": source_name or file_path.name, "doc_id": doc_id}


def load_pdf(file_path: str | Path, source_name: str | None = None) -> list[Document]:
    """Load a PDF file into one LangChain document per page.

    Args:
        file_path: Path to a PDF file.
        source_name: Optional original filename for metadata.

    Returns:
        list[Document]: Page-level documents with source, page, and doc_id metadata.
    """

    path = Path(file_path)
    doc_id = _build_doc_id(path, source_name)
    reader = PdfReader(str(path))
    documents: list[Document] = []

    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        metadata = _base_metadata(path, doc_id, source_name)
        metadata["page"] = str(page_index)
        documents.append(Document(page_content=text, metadata=metadata))

    return documents


def load_docx(file_path: str | Path, source_name: str | None = None) -> list[Document]:
    """Load a DOCX file into a LangChain document.

    Args:
        file_path: Path to a DOCX file.
        source_name: Optional original filename for metadata.

    Returns:
        list[Document]: A single document with source, page, and doc_id metadata.
    """

    path = Path(file_path)
    doc_id = _build_doc_id(path, source_name)
    docx = DocxDocument(str(path))
    text = "\n".join(paragraph.text for paragraph in docx.paragraphs if paragraph.text)
    metadata = _base_metadata(path, doc_id, source_name)
    metadata["page"] = "1"
    return [Document(page_content=text, metadata=metadata)] if text.strip() else []


def load_txt(file_path: str | Path, source_name: str | None = None) -> list[Document]:
    """Load a plain text file into a LangChain document.

    Args:
        file_path: Path to a text file.
        source_name: Optional original filename for metadata.

    Returns:
        list[Document]: A single document with source, page, and doc_id metadata.
    """

    path = Path(file_path)
    doc_id = _build_doc_id(path, source_name)
    text = path.read_text(encoding="utf-8")
    metadata = _base_metadata(path, doc_id, source_name)
    metadata["page"] = "1"
    return [Document(page_content=text, metadata=metadata)] if text.strip() else []


def load_md(file_path: str | Path, source_name: str | None = None) -> list[Document]:
    """Load a Markdown file into a LangChain document.

    Args:
        file_path: Path to a Markdown file.
        source_name: Optional original filename for metadata.

    Returns:
        list[Document]: A single document with source, page, and doc_id metadata.
    """

    return load_txt(file_path, source_name)


def load_document(file_path: str | Path, source_name: str | None = None) -> list[Document]:
    """Load a supported document type.

    Args:
        file_path: Path to a PDF, DOCX, TXT, or Markdown file.
        source_name: Optional original filename for metadata.

    Raises:
        ValueError: If the file extension is unsupported.

    Returns:
        list[Document]: Loaded LangChain documents.
    """

    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(path, source_name)
    if extension == ".docx":
        return load_docx(path, source_name)
    if extension == ".txt":
        return load_txt(path, source_name)
    if extension == ".md":
        return load_md(path, source_name)

    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise ValueError(f"Unsupported file type '{extension}'. Supported types: {supported}")
