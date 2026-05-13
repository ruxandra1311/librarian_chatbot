import argparse
import os
import re
from typing import Any, Dict, List, Optional

from docx import Document
import openai
import pinecone


def is_section_heading(paragraph_text: str, style_name: Optional[str]) -> bool:
    """Return True for paragraphs that look like a book/section heading."""
    if not paragraph_text:
        return False

    text = paragraph_text.strip()
    if style_name:
        style_lower = style_name.lower()
        if "heading" in style_lower or "title" in style_lower:
            return True

    normalized = text.lower()
    if normalized.startswith("book") or normalized.startswith("title") or normalized.startswith("chapter"):
        return True

    if len(text.split()) <= 8 and text == text.upper() and any(c.isalpha() for c in text):
        return True

    if re.match(r"^[A-Z][A-Za-z0-9 ,.\-()':&]+$", text) and len(text) < 80 and text.endswith(('.', '?', '!', ':')) is False:
        return True

    return False


def normalize_section_title(text: Optional[str], default: str) -> str:
    """Return a clean section title or default if text is empty."""
    if not text:
        return default
    return re.sub(r"\s+", " ", text.strip())


def load_docx_sections(docx_path: str) -> List[Dict[str, str]]:
    """Parse a .docx into book/section summaries with titles and text."""
    if not os.path.exists(docx_path):
        raise FileNotFoundError(f"Docx file not found: {docx_path}")

    document = Document(docx_path)
    sections: List[Dict[str, str]] = []
    current_title: Optional[str] = None
    current_lines: List[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        style_name = paragraph.style.name if paragraph.style else None

        if is_section_heading(text, style_name):
            if current_lines:
                sections.append({
                    "title": normalize_section_title(current_title, f"Summary {len(sections) + 1}"),
                    "text": "\n\n".join(current_lines),
                })
                current_lines = []
            current_title = text
            continue

        if text:
            current_lines.append(text)

    if current_lines:
        sections.append({
            "title": normalize_section_title(current_title, f"Summary {len(sections) + 1}"),
            "text": "\n\n".join(current_lines),
        })

    if len(sections) <= 1:
        full_text = "\n\n".join([paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()])
        sections = []
        for idx, block in enumerate(re.split(r"\n\s*\n{2,}", full_text)):
            block_text = block.strip()
            if block_text:
                sections.append({
                    "title": f"Summary {idx + 1}",
                    "text": block_text,
                })

    return sections


def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks for embedding."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def init_pinecone(api_key: str, environment: str) -> pinecone.Pinecone:
    """Create a Pinecone client using API key and environment."""
    if not api_key or not environment:
        raise ValueError("Pinecone API key and environment are required")
    return pinecone.Pinecone(api_key=api_key, environment=environment)


def get_pinecone_index(client: pinecone.Pinecone, index_name: str) -> Any:
    """Return a Pinecone index object for an existing online index."""
    try:
        existing_indexes = client.list_indexes()
    except Exception as e:
        raise RuntimeError(
            f"Failed to list Pinecone indexes. Check your API key and environment: {e}"
        )
    
    index_names = [idx.name for idx in existing_indexes.indexes] if hasattr(existing_indexes, 'indexes') else existing_indexes
    
    if index_name not in index_names:
        raise RuntimeError(
            f"Pinecone index '{index_name}' does not exist. Available indexes: {index_names}"
        )
    return client.Index(index_name)


def get_openai_embeddings(inputs: List[str], openai_api_key: str, model: str = "text-embedding-3-small") -> List[List[float]]:
    """Request embeddings from OpenAI for a list of text chunks."""
    if not inputs:
        return []

    if not openai_api_key:
        raise ValueError("OpenAI API key is required")

    client = openai.OpenAI(api_key=openai_api_key)
    response = client.embeddings.create(model=model, input=inputs)

    embeddings: List[List[float]] = []
    for record in response.data:
        if isinstance(record, dict):
            embeddings.append(record["embedding"])
        else:
            embeddings.append(getattr(record, "embedding"))
    return embeddings


def upsert_docx_to_pinecone(
    docx_path: str,
    index_name: str,
    openai_api_key: str,
    pinecone_api_key: str,
    pinecone_environment: str,
    chunk_size: int = 250,
    chunk_overlap: int = 50,
    embedding_model: str = "text-embedding-3-small",
) -> Dict[str, Any]:
    """Load a DOCX file, embed its text, and upsert vectors into Pinecone."""
    sections = load_docx_sections(docx_path)
    if not sections:
        raise RuntimeError("No sections found in DOCX file.")

    all_chunks: List[Dict[str, Any]] = []
    for section_index, section in enumerate(sections):
        section_title = section["title"]
        section_text = section["text"]
        section_chunks = chunk_text(section_text, chunk_size=chunk_size, overlap=chunk_overlap)

        if not section_chunks and section_text:
            section_chunks = [section_text]

        for chunk_index, chunk in enumerate(section_chunks):
            all_chunks.append({
                "section_index": section_index,
                "section_title": section_title,
                "chunk_index": chunk_index,
                "text": chunk,
            })

    embeddings = get_openai_embeddings(
        [chunk["text"] for chunk in all_chunks],
        openai_api_key=openai_api_key,
        model=embedding_model,
    )

    if not embeddings:
        raise RuntimeError("No embeddings were created. Check the input file and API configuration.")

    client = init_pinecone(api_key=pinecone_api_key, environment=pinecone_environment)
    index = get_pinecone_index(client, index_name)

    vectors = []
    basename = os.path.basename(docx_path)
    for chunk, embedding in zip(all_chunks, embeddings):
        metadata = {
            "source": basename,
            "section_title": chunk["section_title"],
            "section_index": chunk["section_index"],
            "chunk_index": chunk["chunk_index"],
            "text_preview": chunk["text"][:500],
        }
        vector_id = f"{basename}-{chunk['section_index']}-{chunk['chunk_index']}"
        vectors.append((vector_id, embedding, metadata))

    upsert_response = index.upsert(vectors=vectors)
    return {
        "index_name": index_name,
        "document": basename,
        "sections_uploaded": len(sections),
        "chunks_uploaded": len(vectors),
        "pinecone_response": upsert_response,
    }


def load_settings() -> Dict[str, str]:
    """Load required settings from environment variables."""
    return {
        "openai_api_key": os.environ.get("OPENAI_API_KEY", ""),
        "pinecone_api_key": os.environ.get("PINECONE_API_KEY", ""),
        "pinecone_environment": os.environ.get("PINECONE_ENVIRONMENT", os.environ.get("PINECONE_ENV", "")),
        "pinecone_index_name": os.environ.get("PINECONE_INDEX_NAME", "librarian-book-summaries"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed a DOCX file and upload vectors to Pinecone.")
    parser.add_argument("--docx", default=os.path.join("app", "data", "book_summaries.docx"), help="Path to the DOCX file to embed.")
    parser.add_argument("--index-name", default=None, help="Existing Pinecone index name.")
    parser.add_argument("--chunk-size", type=int, default=250, help="Number of words per text chunk.")
    parser.add_argument("--chunk-overlap", type=int, default=50, help="Number of overlapping words between chunks.")
    parser.add_argument("--openai-api-key", default=None, help="OpenAI API key.")
    parser.add_argument("--pinecone-api-key", default=None, help="Pinecone API key.")
    parser.add_argument("--pinecone-environment", default=None, help="Pinecone environment.")
    parser.add_argument("--embedding-model", default="text-embedding-3-small", help="OpenAI embedding model.")

    args = parser.parse_args()
    settings = load_settings()

    openai_api_key = args.openai_api_key or settings["openai_api_key"]
    pinecone_api_key = args.pinecone_api_key or settings["pinecone_api_key"]
    pinecone_environment = args.pinecone_environment or settings["pinecone_environment"]
    index_name = args.index_name or settings["pinecone_index_name"]

    result = upsert_docx_to_pinecone(
        docx_path=args.docx,
        index_name=index_name,
        openai_api_key=openai_api_key,
        pinecone_api_key=pinecone_api_key,
        pinecone_environment=pinecone_environment,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.embedding_model,
    )

    print("Uploaded document to Pinecone:")
    print(f"  Index name: {result['index_name']}")
    print(f"  Document: {result['document']}")
    print(f"  Sections uploaded: {result['sections_uploaded']}")
    print(f"  Chunks uploaded: {result['chunks_uploaded']}")


if __name__ == "__main__":
    main()
