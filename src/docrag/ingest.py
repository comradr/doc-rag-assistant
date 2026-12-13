"""Загрузка и разбиение документов (.md, .txt, .pdf) на чанки с метаданными источников."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    section: str
    page: int | None
    text: str


def _split_with_overlap(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    out: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        out.append(text[start : start + chunk_size].strip())
        if start + chunk_size >= len(text):
            break
        start += step
    return [c for c in out if c]


def load_markdown(path: Path, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    sections: list[tuple[str, str]] = []
    title, buf = path.stem, []
    for line in raw.splitlines():
        if line.startswith("## "):
            if buf and "\n".join(buf).strip():
                sections.append((title, "\n".join(buf).strip()))
            title, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line)
    if buf and "\n".join(buf).strip():
        sections.append((title, "\n".join(buf).strip()))

    chunks: list[Chunk] = []
    for s_idx, (sec_title, body) in enumerate(sections, 1):
        for p_idx, part in enumerate(_split_with_overlap(body, chunk_size, overlap), 1):
            chunks.append(Chunk(
                chunk_id=f"{path.name}#s{s_idx}p{p_idx}",
                source=path.name,
                section=sec_title,
                page=None,
                text=part,
            ))
    return chunks


def load_pdf(path: Path, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Для чтения PDF установите pypdf: pip install pypdf") from exc

    reader = PdfReader(str(path))
    chunks: list[Chunk] = []
    for page_num, page in enumerate(reader.pages, 1):
        text = (page.extract_text() or "").strip()
        for p_idx, part in enumerate(_split_with_overlap(text, chunk_size, overlap), 1):
            chunks.append(Chunk(
                chunk_id=f"{path.name}#p{page_num}c{p_idx}",
                source=path.name,
                section=f"стр. {page_num}",
                page=page_num,
                text=part,
            ))
    return chunks


def load_directory(docs_dir: Path, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.iterdir()):
        if not path.is_file():
            continue
        suf = path.suffix.lower()
        if suf in {".md", ".txt"}:
            chunks.extend(load_markdown(path, chunk_size, overlap))
        elif suf == ".pdf":
            chunks.extend(load_pdf(path, chunk_size, overlap))
    if not chunks:
        raise ValueError(f"В каталоге {docs_dir} не найдено поддерживаемых документов (.md, .txt, .pdf)")
    return chunks
