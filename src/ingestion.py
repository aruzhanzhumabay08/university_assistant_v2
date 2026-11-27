import re
from pathlib import Path
from pypdf import PdfReader
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

SUPPORTED = {".txt", ".md", ".pdf"}


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_metadata(path: Path, text: str) -> dict:
    title = path.stem.replace("_", " ").title()
    category = "General"
    for line in text.splitlines()[:15]:
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
        elif stripped.lower().startswith("category:"):
            category = stripped.split(":", 1)[1].strip()
    return {"title": title, "category": category}


def split_by_markdown_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in lines:
        if re.match(r"^#{1,3}\s+", line.strip()):
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = re.sub(r"^#{1,3}\s+", "", line.strip())
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, current_lines))

    return [(heading, "\n".join(body).strip()) for heading, body in sections if "\n".join(body).strip()]


def chunk_section(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if overlap >= size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    if len(cleaned) <= size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        if end < len(cleaned):
            # Prefer breaking on paragraph or sentence boundary
            boundary = max(cleaned.rfind("\n\n", start, end), cleaned.rfind(". ", start, end))
            if boundary > start + size // 2:
                end = boundary + 1
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_chunks(folder: str = "data/documents") -> list[dict]:
    result: list[dict] = []
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Documents folder not found: {root.resolve()}")

    for path in sorted(root.glob("**/*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            text = read_file(path)
            meta = extract_metadata(path, text)
            sections = split_by_markdown_sections(text) if path.suffix.lower() == ".md" else [("Document", text)]
            chunk_idx = 0
            for section_name, section_text in sections:
                for chunk in chunk_section(section_text):
                    result.append({
                        "text": chunk,
                        "source": path.as_posix(),
                        "title": meta["title"],
                        "category": meta["category"],
                        "section": section_name,
                        "chunk_index": chunk_idx,
                    })
                    chunk_idx += 1
    return result
