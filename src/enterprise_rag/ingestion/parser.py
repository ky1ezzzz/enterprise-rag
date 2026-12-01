"""Enterprise document parser powered by Docling.

Converts PDF, Word, PowerPoint, HTML, Markdown, and plain text files into
normalized Markdown plus a hierarchical section tree (`ParsedDocument`),
persisting intermediate artifacts under `data/parsed/` for reproducibility.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument, SectionHeaderItem, TableItem
from loguru import logger

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.schemas import DocumentSection, ParsedDocument

SUPPORTED_DOCLING_EXTENSIONS = {".pdf", ".docx", ".pptx", ".html", ".htm", ".md"}
SUPPORTED_TEXT_EXTENSIONS = {".txt"}
SUPPORTED_EXTENSIONS = SUPPORTED_DOCLING_EXTENSIONS | SUPPORTED_TEXT_EXTENSIONS

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{0,}:?\s*$", re.MULTILINE)
_IMAGE_PLACEHOLDER_RE = re.compile(r"^\s*<!--\s*image\s*-->\s*$", re.MULTILINE)


def _remove_repeated_boilerplate(
    markdown_text: str,
    *,
    min_repeats: int = 3,
    max_line_length: int = 60,
) -> str:
    """Drop short non-structural lines repeated across pages (headers/footers/nav noise)."""
    lines = markdown_text.splitlines()
    in_fence = False
    fence_marker = ""
    candidates: list[str] = []

    for raw_line in lines:
        stripped = raw_line.strip()
        fence_match = _FENCE_RE.match(raw_line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif raw_line.lstrip().startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            continue
        if in_fence or not stripped:
            continue
        if (
            len(stripped) <= max_line_length
            and not stripped.startswith(("#", "-", "*", ">", "|", "```", "~~~"))
            and not re.match(r"^\d+[.)]\s+", stripped)
        ):
            candidates.append(stripped)

    counts = Counter(candidates)
    boilerplate = {line for line, freq in counts.items() if freq >= min_repeats}
    if not boilerplate:
        return markdown_text

    in_fence = False
    fence_marker = ""
    kept: list[str] = []
    for raw_line in lines:
        fence_match = _FENCE_RE.match(raw_line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif raw_line.lstrip().startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            kept.append(raw_line)
            continue
        if not in_fence and raw_line.strip() in boilerplate:
            continue
        kept.append(raw_line)
    return "\n".join(kept)


def clean_markdown(
    markdown_text: str,
    noise_patterns: list[str] | None = None,
    *,
    dedup_boilerplate: bool = True,
) -> str:
    """Normalize Docling Markdown by stripping image placeholders, repeated boilerplate, and extra blank lines."""
    text = _IMAGE_PLACEHOLDER_RE.sub("", markdown_text)
    if noise_patterns:
        for pattern in noise_patterns:
            text = re.sub(pattern, "", text, flags=re.MULTILINE)
    if dedup_boilerplate:
        text = _remove_repeated_boilerplate(text)

    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def compute_doc_id(file_path: Path) -> str:
    """Compute a deterministic 16-char document ID from file content SHA-256."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:16]


def _has_markdown_table(text: str) -> bool:
    """Detect whether a Markdown block contains a table."""
    return bool(_TABLE_SEP_RE.search(text))


def split_markdown_into_sections(
    markdown_text: str,
    heading_pages: dict[str, list[int]] | None = None,
) -> list[DocumentSection]:
    """Split Markdown into hierarchical sections while respecting fenced code blocks."""
    lines = markdown_text.splitlines()
    sections: list[DocumentSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_title = ""
    current_level = 0
    current_path: list[str] = []
    buffer: list[str] = []
    in_code_fence = False
    fence_marker = ""

    def flush_section() -> None:
        body = "\n".join(buffer).strip()
        if not body and not current_title:
            return
        pages = heading_pages.get(current_title, []) if heading_pages and current_title else []
        sections.append(
            DocumentSection(
                title=current_title,
                level=current_level,
                heading_path=list(current_path),
                content=body,
                page_numbers=pages,
                has_table=_has_markdown_table(body),
            )
        )

    for line in lines:
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_code_fence:
                in_code_fence = True
                fence_marker = marker
            elif line.lstrip().startswith(fence_marker):
                in_code_fence = False
                fence_marker = ""
            buffer.append(line)
            continue

        if not in_code_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                flush_section()
                buffer.clear()

                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))

                current_title = title
                current_level = level
                current_path = [item[1] for item in heading_stack]
                continue

        buffer.append(line)

    flush_section()
    return sections


def _extract_docling_stats(doc: DoclingDocument) -> tuple[dict[str, list[int]], int, int]:
    """Collect heading-to-page mapping, table count, and heading count from DoclingDocument."""
    heading_pages: dict[str, list[int]] = defaultdict(list)
    table_count = 0
    heading_count = 0

    for item, _level in doc.iterate_items():
        if isinstance(item, TableItem):
            table_count += 1
        elif isinstance(item, SectionHeaderItem):
            heading_count += 1
            text = (item.text or "").strip()
            if text and item.prov:
                for prov in item.prov:
                    if prov.page_no not in heading_pages[text]:
                        heading_pages[text].append(prov.page_no)

    return dict(heading_pages), table_count, heading_count


def _read_text_with_fallback(file_path: Path) -> str:
    """Read plain text files supporting UTF-8 and common Chinese encodings."""
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(encoding="utf-8", errors="replace")


class EnterpriseDocumentParser:
    """Layout-aware enterprise document converter built on Docling."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        do_ocr: bool = False,
        auto_ocr_fallback: bool = True,
        table_mode: str = "fast",
        noise_patterns: list[str] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.do_ocr = do_ocr
        self.auto_ocr_fallback = auto_ocr_fallback
        self.table_mode = table_mode
        self.noise_patterns = noise_patterns or []
        self._converters: dict[bool, DocumentConverter] = {}

    def _get_converter(self, *, enable_ocr: bool) -> DocumentConverter:
        if enable_ocr in self._converters:
            return self._converters[enable_ocr]

        pdf_options = PdfPipelineOptions(
            do_ocr=enable_ocr,
            do_table_structure=True,
        )
        pdf_options.table_structure_options.mode = (
            TableFormerMode.ACCURATE
            if self.table_mode.lower() == "accurate"
            else TableFormerMode.FAST
        )

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
            }
        )
        self._converters[enable_ocr] = converter
        return converter

    def _artifact_paths(self, doc_id: str, file_path: Path) -> tuple[Path, Path]:
        safe_stem = re.sub(r"[^\w\-.]+", "_", file_path.stem).strip("_") or "document"
        prefix = f"{doc_id}_{safe_stem}"
        return (
            self.settings.parsed_dir / f"{prefix}.md",
            self.settings.parsed_dir / f"{prefix}.json",
        )

    def parse_file(self, file_path: Path | str, *, force: bool = False) -> ParsedDocument:
        """Parse a single supported document into a normalized `ParsedDocument`."""
        path = Path(file_path).resolve()
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")

        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        doc_id = compute_doc_id(path)
        md_out, json_out = self._artifact_paths(doc_id, path)

        if not force and json_out.exists():
            logger.info("Loading cached parsed document: {}", json_out.name)
            return ParsedDocument.model_validate_json(json_out.read_text(encoding="utf-8")).model_copy(
                update={"source_path": str(path), "filename": path.name}
            )

        logger.info("Parsing document [{}]: {}", suffix, path.name)
        if suffix in SUPPORTED_TEXT_EXTENSIONS:
            markdown_text = clean_markdown(
                _read_text_with_fallback(path),
                noise_patterns=self.noise_patterns,
            )
            sections = split_markdown_into_sections(markdown_text)
            parsed = ParsedDocument(
                doc_id=doc_id,
                filename=path.name,
                source_path=str(path),
                file_type=suffix,
                markdown_text=markdown_text,
                sections=sections,
                metadata={
                    "parser": "plain_text",
                    "section_count": len(sections),
                    "char_count": len(markdown_text),
                },
            )
        else:
            parsed = self._parse_with_docling(path, doc_id, suffix)

        md_out.write_text(parsed.markdown_text, encoding="utf-8")
        json_out.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
        logger.info(
            "Saved parsed artifacts -> {} ({} sections, {} chars)",
            json_out.name,
            len(parsed.sections),
            len(parsed.markdown_text),
        )
        return parsed

    def _parse_with_docling(self, path: Path, doc_id: str, suffix: str) -> ParsedDocument:
        ocr_used = self.do_ocr
        converter = self._get_converter(enable_ocr=ocr_used)
        result = converter.convert(path)
        docling_doc = result.document
        markdown_text = docling_doc.export_to_markdown().strip()

        # Scanned PDF fallback: retry with OCR if born-digital extraction is nearly empty.
        non_ws_chars = len(re.sub(r"\s+", "", markdown_text))
        if (
            suffix == ".pdf"
            and not ocr_used
            and self.auto_ocr_fallback
            and non_ws_chars < 100
        ):
            logger.warning(
                "Extracted text for '{}' is only {} non-whitespace chars; retrying with OCR enabled.",
                path.name,
                non_ws_chars,
            )
            ocr_used = True
            converter = self._get_converter(enable_ocr=True)
            result = converter.convert(path)
            docling_doc = result.document
            markdown_text = docling_doc.export_to_markdown().strip()

        heading_pages, table_count, heading_count = _extract_docling_stats(docling_doc)
        markdown_text = clean_markdown(markdown_text, noise_patterns=self.noise_patterns)
        sections = split_markdown_into_sections(markdown_text, heading_pages=heading_pages)
        page_count = len(docling_doc.pages) if hasattr(docling_doc, "pages") else 0

        return ParsedDocument(
            doc_id=doc_id,
            filename=path.name,
            source_path=str(path),
            file_type=suffix,
            markdown_text=markdown_text,
            sections=sections,
            metadata={
                "parser": "docling",
                "ocr_used": ocr_used,
                "table_mode": self.table_mode,
                "page_count": page_count,
                "table_count": table_count,
                "heading_count": heading_count,
                "section_count": len(sections),
                "char_count": len(markdown_text),
            },
        )

    def parse_directory(
        self,
        input_dir: Path | None = None,
        *,
        force: bool = False,
    ) -> list[ParsedDocument]:
        """Parse all supported documents under `input_dir` (defaults to `data/raw/`)."""
        target_dir = Path(input_dir) if input_dir else self.settings.raw_dir
        files = sorted(
            p
            for p in target_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            logger.warning("No supported documents found in {}", target_dir)
            return []

        return [self.parse_file(file_path, force=force) for file_path in files]


if __name__ == "__main__":
    parser = EnterpriseDocumentParser()
    docs = parser.parse_directory()
    for doc in docs:
        print(
            f"[OK] {doc.filename} | id={doc.doc_id} | "
            f"pages={doc.metadata.get('page_count', '-')} | "
            f"sections={len(doc.sections)} | "
            f"tables={doc.metadata.get('table_count', 0)} | "
            f"chars={len(doc.markdown_text)}"
        )
