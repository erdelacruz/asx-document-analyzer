"""
reader.py
---------
PDF Text Extractor stage in the document analysis pipeline.

Responsible for opening a document and returning its raw text content
together with a small metadata dict.

Supported formats
-----------------
  .pdf   -- extracted via PyMuPDF (fitz)
  .docx  -- extracted via python-docx (paragraphs + table cells)
  .txt / .md / .rst -- read directly as UTF-8 text

Dependencies are imported lazily so the module can be imported even when
a particular library (e.g. PyMuPDF) is not installed; a helpful
ImportError is raised only when that specific file type is actually used.
"""

from pathlib import Path
from typing import Tuple

try:
    import fitz  # PyMuPDF
    _PDF_AVAILABLE = True
except ImportError:
    _PDF_AVAILABLE = False

try:
    import docx
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False


class DocumentReader:
    """
    Reads a document from disk and returns (plain_text, metadata).

    plain_text : str
        The full textual content of the document, normalised to newline-
        separated lines.

    metadata : dict
        A small dict with at least a "type" key and one size metric:
          PDF  -> {"type": "PDF",  "pages": N}
          DOCX -> {"type": "DOCX", "paragraphs": N}
          text -> {"type": "TXT",  "lines": N}
    """

    SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".rst"}

    def read(self, path: str) -> Tuple[str, dict]:
        """
        Dispatch to the correct reader based on the file extension.

        Parameters
        ----------
        path : str
            Absolute or relative path to the document.

        Returns
        -------
        (text, meta) : Tuple[str, dict]

        Raises
        ------
        ValueError   -- file extension is not in SUPPORTED
        ImportError  -- required library for this format is not installed
        """
        p = Path(path)
        suffix = p.suffix.lower()

        if suffix not in self.SUPPORTED:
            raise ValueError(
                f"Unsupported file type '{suffix}'. "
                f"Supported: {', '.join(sorted(self.SUPPORTED))}"
            )

        if suffix == ".pdf":
            return self._read_pdf(path)
        elif suffix == ".docx":
            return self._read_docx(path)
        else:
            return self._read_text(path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_pdf(self, path: str) -> Tuple[str, dict]:
        """
        Extract text from every page of a PDF using PyMuPDF (fitz).

        PyMuPDF provides fast, high-fidelity text extraction that preserves
        reading order and handles complex layouts well.  Each page is
        extracted as plain text; table content is included automatically
        because fitz extracts all text blocks in reading order.
        """
        if not _PDF_AVAILABLE:
            raise ImportError(
                "PyMuPDF is required for PDF support.\n"
                "Install it with: pip install PyMuPDF"
            )

        pages_text = []
        with fitz.open(path) as pdf:
            meta = {"type": "PDF", "pages": len(pdf)}
            for page in pdf:
                # Extract text in reading order; "text" mode gives plain text
                text = page.get_text("text")

                # Also attempt structured table extraction (PyMuPDF >= 1.23)
                try:
                    for table in page.find_tables():
                        rows = []
                        for row in table.rows:
                            cells = [
                                (cell.text.strip() if cell and cell.text else "")
                                for cell in row.cells
                            ]
                            row_str = "  |  ".join(c for c in cells)
                            if row_str.strip():
                                rows.append(row_str)
                        if rows:
                            text += "\n" + "\n".join(rows)
                except AttributeError:
                    # find_tables() not available in this PyMuPDF version
                    pass

                if text.strip():
                    pages_text.append(text)

        return "\n\n".join(pages_text), meta

    def _read_docx(self, path: str) -> Tuple[str, dict]:
        """
        Extract text from a Word (.docx) document.

        Iterates over paragraphs first (preserves heading/body order),
        then appends any table cells so that action-item tables are included.
        """
        if not _DOCX_AVAILABLE:
            raise ImportError(
                "python-docx is required for DOCX support.\n"
                "Install it with: pip install python-docx"
            )

        doc = docx.Document(path)
        paragraphs = []

        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)

        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    paragraphs.append("  |  ".join(cells))

        meta = {"type": "DOCX", "paragraphs": len(paragraphs)}
        return "\n".join(paragraphs), meta

    def _read_text(self, path: str) -> Tuple[str, dict]:
        """
        Read a plain-text file (.txt, .md, .rst) as UTF-8.
        """
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()

        suffix = Path(path).suffix.upper().lstrip(".")
        meta = {"type": suffix or "TXT", "lines": text.count("\n") + 1}
        return text, meta
