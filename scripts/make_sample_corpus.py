"""Render the specimen contract into the formats the pipeline's loaders accept.

`data/sample/` holds the corpus as plain text and CSV, because those are the formats worth
keeping under version control -- readable, diffable, editable. The pipeline's default and
best-tested path, though, is `PDFMinerLoader`, so the PDF is generated here rather than
committed.

The PDF writer is deliberately dependency-free. Adding reportlab (or a headless
LibreOffice) to produce a fixture would mean the test corpus could not be built on a
machine that has not installed the optional extras -- which is exactly the reproducibility
problem this repo already had. A text-only PDF is about eighty lines of it, so we write it.

Usage:
    python scripts/make_sample_corpus.py                 # render the PDF
    python scripts/make_sample_corpus.py --docx          # also a .docx, if python-docx is present
    python scripts/make_sample_corpus.py --check         # verify the PDF parses back
"""

import argparse
import pathlib
import sys
import textwrap

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "data" / "sample"
SOURCE_TXT = SAMPLE_DIR / "northwind_advisory_agreement.txt"

# US Letter, generous margins, monospaced so the contract's own indentation survives.
PAGE_WIDTH, PAGE_HEIGHT = 612, 792
MARGIN_X, TOP_Y = 54, 744
FONT_SIZE, LEADING = 9.0, 11.5
LINES_PER_PAGE = 58
WRAP_AT = 96


def paginate(text: str) -> list[list[str]]:
    """Wrap and split the source text into pages of rendered lines."""
    lines: list[str] = []
    for raw in text.splitlines():
        if not raw.strip():
            lines.append("")
            continue
        indent = " " * (len(raw) - len(raw.lstrip()))
        wrapped = textwrap.wrap(
            raw.strip(), width=WRAP_AT - len(indent),
            break_long_words=False, break_on_hyphens=False,
        ) or [""]
        lines.extend(indent + piece for piece in wrapped)

    return [lines[i:i + LINES_PER_PAGE] for i in range(0, len(lines), LINES_PER_PAGE)]


def _pdf_text(line: str) -> bytes:
    """Escape one line for a PDF literal string.

    PDF literal strings use ( ) as delimiters and \\ as the escape, so those three
    characters must be escaped -- and a contract is full of parenthesised numbers like
    "(30) days", which is exactly where an unescaped writer produces a corrupt file.
    """
    out = line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    # WinAnsi covers the Latin-1 range; anything above it is not representable here.
    return out.encode("latin-1", errors="replace")


def build_pdf(pages: list[list[str]]) -> bytes:
    """Assemble a minimal, valid, text-only PDF with a correct xref table."""
    objects: dict[int, bytes] = {}
    page_ids = [4 + 2 * i for i in range(len(pages))]

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = (f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>").encode()
    objects[3] = (b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier "
                  b"/Encoding /WinAnsiEncoding >>")

    for index, page_lines in enumerate(pages):
        page_id = page_ids[index]
        content_id = page_id + 1

        stream = [b"BT", f"/F1 {FONT_SIZE} Tf".encode(), f"{LEADING} TL".encode(),
                  f"{MARGIN_X} {TOP_Y} Td".encode()]
        for line in page_lines:
            stream.append(b"(" + _pdf_text(line) + b") Tj T*")
        stream.append(b"ET")
        payload = b"\n".join(stream)

        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode()
        objects[content_id] = (f"<< /Length {len(payload)} >>\nstream\n".encode()
                              + payload + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for obj_id in sorted(objects):
        offsets[obj_id] = len(out)
        out += f"{obj_id} 0 obj\n".encode() + objects[obj_id] + b"\nendobj\n"

    # The xref table must be byte-exact: every entry is a fixed 20-byte record, and a
    # reader that cannot parse it rejects the whole file.
    xref_start = len(out)
    highest = max(objects)
    out += f"xref\n0 {highest + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for obj_id in range(1, highest + 1):
        if obj_id in offsets:
            out += f"{offsets[obj_id]:010d} 00000 n \n".encode()
        else:                                    # no gaps are generated, but be correct
            out += b"0000000000 65535 f \n"
    out += (f"trailer\n<< /Size {highest + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n").encode()
    return bytes(out)


def write_docx(text: str, out_path: pathlib.Path) -> bool:
    """Optional .docx, to exercise UnstructuredWordDocumentLoader."""
    try:
        from docx import Document
    except ImportError:
        print("  skipped .docx: python-docx is not installed "
              "(pip install -r requirements.txt)")
        return False
    document = Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    document.save(out_path)
    return True


def check_pdf(path: pathlib.Path) -> int:
    """Parse the PDF back with the loader the app actually uses."""
    try:
        from pdfminer.high_level import extract_text
    except ImportError:
        print("  cannot check: pdfminer.six is not installed")
        return 1

    extracted = extract_text(str(path))
    expected = [
        "ADVISORY SERVICES AGREEMENT", "USD 180", "3.01", "sixty (60) hours",
        "fifteen (15) business days", "seventy per cent", "laws of Kenya", "SPECIMEN",
    ]
    missing = [needle for needle in expected if needle.lower() not in extracted.lower()]
    print(f"  parsed back {len(extracted):,} characters")
    if missing:
        print(f"  MISSING from extracted text: {missing}")
        return 1
    print(f"  all {len(expected)} spot-checked strings survived the round trip")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docx", action="store_true", help="also render a .docx")
    parser.add_argument("--check", action="store_true",
                        help="parse the PDF back with pdfminer and spot-check it")
    args = parser.parse_args(argv)

    if not SOURCE_TXT.exists():
        raise SystemExit(f"missing source text: {SOURCE_TXT}")

    text = SOURCE_TXT.read_text(encoding="utf-8")
    pages = paginate(text)

    pdf_path = SOURCE_TXT.with_suffix(".pdf")
    pdf_path.write_bytes(build_pdf(pages))
    print(f"wrote {pdf_path.relative_to(REPO_ROOT)} "
          f"({len(pages)} pages, {pdf_path.stat().st_size:,} bytes)")

    if args.docx:
        docx_path = SOURCE_TXT.with_suffix(".docx")
        if write_docx(text, docx_path):
            print(f"wrote {docx_path.relative_to(REPO_ROOT)}")

    return check_pdf(pdf_path) if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
