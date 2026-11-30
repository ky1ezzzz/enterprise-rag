"""Structure-aware Parent-Child chunking with atomic table and code-block preservation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import tiktoken
from loguru import logger

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.schemas import ChildChunk, DocumentSection, ParentChunk, ParsedDocument

_FENCE_OPEN_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_SEP_LINE_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{0,}:?\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?;；\n])")


@dataclass(frozen=True)
class AtomicBlock:
    """An indivisible Markdown unit (code fence, table, or paragraph)."""

    kind: str  # "code" | "table" | "paragraph"
    text: str


class TokenCounter:
    """Exact tiktoken counter with deterministic fallback when encoding data is unavailable."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        try:
            self._encoding = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._encoding = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        return max(1, len(text) // 2)


def parse_atomic_blocks(text: str) -> list[AtomicBlock]:
    """Split Markdown body into code blocks, tables, and paragraphs without breaking structures."""
    lines = text.splitlines()
    blocks: list[AtomicBlock] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        # 1. Fenced code block
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            buf = [line]
            i += 1
            while i < n:
                buf.append(lines[i])
                if lines[i].lstrip().startswith(marker) and i > 0:
                    i += 1
                    break
                i += 1
            blocks.append(AtomicBlock(kind="code", text="\n".join(buf).strip()))
            continue

        # 2. Markdown table (header row + separator row + 0..N data rows)
        if (
            i + 1 < n
            and "|" in line
            and _TABLE_SEP_LINE_RE.match(lines[i + 1])
        ):
            buf = [line, lines[i + 1]]
            i += 2
            while i < n and lines[i].strip() and "|" in lines[i]:
                buf.append(lines[i])
                i += 1
            blocks.append(AtomicBlock(kind="table", text="\n".join(buf).strip()))
            continue

        # 3. Regular paragraph / list block (terminated by blank line, fence, or table start)
        buf = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            if not nxt.strip():
                break
            if _FENCE_OPEN_RE.match(nxt):
                break
            if i + 1 < n and "|" in nxt and _TABLE_SEP_LINE_RE.match(lines[i + 1]):
                break
            buf.append(nxt)
            i += 1
        blocks.append(AtomicBlock(kind="paragraph", text="\n".join(buf).strip()))

    return blocks


def split_oversized_table(
    table_text: str,
    max_tokens: int,
    counter: TokenCounter,
) -> list[str]:
    """Split an oversized Markdown table by rows while repeating header + separator on every piece."""
    if counter.count(table_text) <= max_tokens:
        return [table_text]

    lines = [line for line in table_text.splitlines() if line.strip()]
    if len(lines) <= 2:
        return [table_text]

    header = lines[:2]
    data_rows = lines[2:]
    pieces: list[str] = []
    current_rows: list[str] = []

    for row in data_rows:
        candidate = "\n".join(header + current_rows + [row])
        if current_rows and counter.count(candidate) > max_tokens:
            pieces.append("\n".join(header + current_rows))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        pieces.append("\n".join(header + current_rows))
    return pieces


def split_oversized_text(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    counter: TokenCounter,
) -> list[str]:
    """Split long prose along sentence boundaries with token-bounded overlap."""
    if counter.count(text) <= max_tokens:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        # Hard character-window fallback for continuous text without punctuation.
        approx_chars = max(50, int(len(text) * (max_tokens / max(1, counter.count(text)))))
        step = max(20, approx_chars - max(0, int(approx_chars * overlap_tokens / max(1, max_tokens))))
        return [text[idx : idx + approx_chars].strip() for idx in range(0, len(text), step) if text[idx : idx + approx_chars].strip()]

    chunks: list[str] = []
    current: list[str] = []

    for sent in sentences:
        candidate = " ".join(current + [sent]).strip()
        if current and counter.count(candidate) > max_tokens:
            chunks.append(" ".join(current).strip())
            # Build tail overlap from the end of `current`
            overlap_buf: list[str] = []
            for prev in reversed(current):
                trial = " ".join([prev] + overlap_buf).strip()
                if overlap_tokens > 0 and counter.count(trial) <= overlap_tokens:
                    overlap_buf.insert(0, prev)
                else:
                    break
            current = overlap_buf + [sent]
        else:
            current.append(sent)

    if current:
        chunks.append(" ".join(current).strip())
    return chunks


def _format_section_text(section: DocumentSection) -> str:
    """Render a section with its heading line so hierarchical meaning is preserved."""
    if section.title:
        prefix = "#" * max(1, min(6, section.level or 2))
        if section.content:
            return f"{prefix} {section.title}\n\n{section.content}"
        return f"{prefix} {section.title}"
    return section.content


def _normalize_sections(sections: list[DocumentSection]) -> list[DocumentSection]:
    """Fold empty container headings into subsequent sections' `heading_path` without losing context."""
    normalized: list[DocumentSection] = []
    pending_empty_titles: list[str] = []

    for sec in sections:
        if not sec.content.strip():
            if sec.title:
                pending_empty_titles.append(sec.title)
            continue

        merged_path = list(sec.heading_path)
        for parent_title in pending_empty_titles:
            if parent_title not in merged_path:
                merged_path.insert(0, parent_title)
        pending_empty_titles.clear()

        normalized.append(
            DocumentSection(
                title=sec.title,
                level=sec.level,
                heading_path=merged_path,
                content=sec.content.strip(),
                page_numbers=list(sec.page_numbers),
                has_table=sec.has_table,
            )
        )
    return normalized


class ParentChildChunker:
    """Builds coarse `ParentChunk` units and fine `ChildChunk` retrieval units."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.counter = TokenCounter()

    def _split_blocks_to_limit(
        self,
        blocks: list[AtomicBlock],
        max_tokens: int,
        overlap_tokens: int,
    ) -> list[str]:
        """Group atomic blocks into chunks <= `max_tokens` without breaking tables/code."""
        pieces: list[str] = []
        current_parts: list[str] = []

        def flush_current() -> None:
            if current_parts:
                pieces.append("\n\n".join(current_parts).strip())
                current_parts.clear()

        for block in blocks:
            if block.kind == "table":
                sub_blocks = split_oversized_table(block.text, max_tokens, self.counter)
            elif block.kind == "code":
                # Keep code block intact unless strictly impossible; never corrupt syntax arbitrarily.
                sub_blocks = [block.text]
            else:
                sub_blocks = split_oversized_text(
                    block.text, max_tokens, overlap_tokens, self.counter
                )

            for sub in sub_blocks:
                candidate = "\n\n".join(current_parts + [sub]).strip()
                if current_parts and self.counter.count(candidate) > max_tokens:
                    flush_current()
                current_parts.append(sub)

        flush_current()
        return pieces

    def _build_parents(self, doc: ParsedDocument) -> list[ParentChunk]:
        sections = _normalize_sections(doc.sections)
        if not sections and doc.markdown_text.strip():
            sections = [
                DocumentSection(
                    title="",
                    level=0,
                    heading_path=[],
                    content=doc.markdown_text.strip(),
                )
            ]

        parents: list[ParentChunk] = []
        max_parent = self.settings.parent_chunk_size

        buf_texts: list[str] = []
        buf_headings: list[str] = []
        buf_pages: list[int] = []
        buf_has_table = False

        def emit_parent(text: str, headings: list[str], pages: list[int], has_table: bool) -> None:
            idx = len(parents) + 1
            parents.append(
                ParentChunk(
                    parent_id=f"{doc.doc_id}_p{idx:04d}",
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    heading_path=headings,
                    content=text,
                    token_count=self.counter.count(text),
                    metadata={
                        "page_numbers": sorted(set(pages)),
                        "has_table": has_table,
                        "source_path": doc.source_path,
                    },
                )
            )

        def flush_buffer() -> None:
            nonlocal buf_has_table
            if not buf_texts:
                return
            combined = "\n\n".join(buf_texts).strip()
            emit_parent(combined, list(buf_headings), list(buf_pages), buf_has_table)
            buf_texts.clear()
            buf_headings.clear()
            buf_pages.clear()
            buf_has_table = False

        for sec in sections:
            sec_text = _format_section_text(sec)
            sec_tokens = self.counter.count(sec_text)

            # Oversized single section: flush current buffer, then split section atomically.
            if sec_tokens > max_parent:
                flush_buffer()
                blocks = parse_atomic_blocks(sec_text)
                split_parts = self._split_blocks_to_limit(blocks, max_parent, overlap_tokens=0)
                for part in split_parts:
                    emit_parent(
                        part,
                        list(sec.heading_path),
                        list(sec.page_numbers),
                        sec.has_table,
                    )
                continue

            candidate = "\n\n".join(buf_texts + [sec_text]).strip()
            if buf_texts and self.counter.count(candidate) > max_parent:
                flush_buffer()

            buf_texts.append(sec_text)
            if not buf_headings and sec.heading_path:
                buf_headings.extend(sec.heading_path)
            elif sec.title and sec.title not in buf_headings:
                # Track top-level context across merged sibling sections
                if not buf_headings:
                    buf_headings.extend(sec.heading_path)
            buf_pages.extend(sec.page_numbers)
            buf_has_table = buf_has_table or sec.has_table

        flush_buffer()
        return parents

    def _build_children(self, doc: ParsedDocument, parents: list[ParentChunk]) -> list[ChildChunk]:
        children: list[ChildChunk] = []
        max_child = self.settings.child_chunk_size
        overlap = self.settings.child_chunk_overlap

        for parent in parents:
            blocks = parse_atomic_blocks(parent.content)
            raw_parts = self._split_blocks_to_limit(blocks, max_child, overlap)

            heading_str = " > ".join(parent.heading_path) if parent.heading_path else "正文"
            breadcrumb = f"[文档: {doc.filename} | 章节: {heading_str}]\n"

            for child_idx, body in enumerate(raw_parts, start=1):
                contextualized = f"{breadcrumb}{body}".strip()
                children.append(
                    ChildChunk(
                        chunk_id=f"{parent.parent_id}_c{child_idx:04d}",
                        parent_id=parent.parent_id,
                        doc_id=doc.doc_id,
                        filename=doc.filename,
                        heading_path=list(parent.heading_path),
                        content=contextualized,
                        token_count=self.counter.count(contextualized),
                        metadata={
                            **parent.metadata,
                            "raw_content": body,
                        },
                    )
                )
        return children

    def chunk_document(self, doc: ParsedDocument) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Generate `(parents, children)` for a parsed document."""
        parents = self._build_parents(doc)
        children = self._build_children(doc, parents)
        logger.info(
            "Chunked '{}': {} parents (avg {} tok), {} children (avg {} tok)",
            doc.filename,
            len(parents),
            round(sum(p.token_count for p in parents) / max(1, len(parents))),
            len(children),
            round(sum(c.token_count for c in children) / max(1, len(children))),
        )
        return parents, children

    def chunk_documents(
        self,
        docs: list[ParsedDocument],
        *,
        persist: bool = True,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """Chunk multiple parsed documents and optionally save artifacts to `data/storage/`."""
        all_parents: list[ParentChunk] = []
        all_children: list[ChildChunk] = []
        for doc in docs:
            parents, children = self.chunk_document(doc)
            all_parents.extend(parents)
            all_children.extend(children)

        if persist:
            self.save_chunks(all_parents, all_children)
        return all_parents, all_children

    def save_chunks(
        self,
        parents: list[ParentChunk],
        children: list[ChildChunk],
    ) -> tuple[Path, Path]:
        """Persist parent and child chunks to `data/storage/` as JSON."""
        parents_path = self.settings.storage_dir / "parents.json"
        children_path = self.settings.storage_dir / "children.json"
        parents_path.write_text(
            json.dumps([p.model_dump() for p in parents], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        children_path.write_text(
            json.dumps([c.model_dump() for c in children], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Saved {} parents and {} children to {}", len(parents), len(children), self.settings.storage_dir)
        return parents_path, children_path


if __name__ == "__main__":
    from enterprise_rag.ingestion.parser import EnterpriseDocumentParser

    settings = get_settings()
    docs = EnterpriseDocumentParser(settings=settings).parse_directory()
    chunker = ParentChildChunker(settings=settings)
    parents, children = chunker.chunk_documents(docs, persist=True)
    print(f"Total parents={len(parents)}, children={len(children)}")
    if children:
        print("\n--- Sample Child Chunk ---")
        print(children[0].content[:400])
