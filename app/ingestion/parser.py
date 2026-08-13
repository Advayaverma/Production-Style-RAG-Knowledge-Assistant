import os
from pathlib import Path
from typing import List, Dict, Any
from pypdf import PdfReader

class DocumentParser:
    """Parses documents of various formats (PDF, TXT, MD) and extracts text along with metadata."""

    @staticmethod
    def parse_pdf(file_path: Path) -> List[Dict[str, Any]]:
        """Extracts text page-by-page from a PDF file.
        
        Args:
            file_path: Path to the PDF file.
            
        Returns:
            A list of dictionaries, each containing:
            - text: The extracted text of the page.
            - page: The page number (1-indexed).
            - document: The name of the file.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        reader = PdfReader(str(file_path))
        pages_data = []
        
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                text = text.strip()
            else:
                text = ""
                
            # Even if empty, we can keep track, but usually we filter empty pages
            if text:
                pages_data.append({
                    "text": text,
                    "page": i + 1,
                    "document": file_path.name
                })
        return pages_data

    @staticmethod
    def parse_txt(file_path: Path) -> List[Dict[str, Any]]:
        """Reads a plain text file.
        
        Args:
            file_path: Path to the TXT file.
            
        Returns:
            A single-element list containing the text, page 1, and document name.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
            
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
            
        if text:
            return [{
                "text": text,
                "page": 1,
                "document": file_path.name
            }]
        return []

    @staticmethod
    def parse_md(file_path: Path) -> List[Dict[str, Any]]:
        """Reads a markdown file.
        
        Args:
            file_path: Path to the MD file.
            
        Returns:
            A single-element list containing the text, page 1, and document name.
        """
        # For basic parsing, MD is treated similarly to plain text.
        # We can expand this later to segment based on markdown headers.
        return DocumentParser.parse_txt(file_path)

    @classmethod
    def parse_file(cls, file_path: str | Path) -> List[Dict[str, Any]]:
        """Dispatches to the correct parser based on file extension.
        
        Args:
            file_path: Path to the document.
            
        Returns:
            A list of page dictionaries containing text and metadata.
        """
        path = Path(file_path)
        ext = path.suffix.lower()
        
        if ext == ".pdf":
            return cls.parse_pdf(path)
        elif ext in (".txt", ".text"):
            return cls.parse_txt(path)
        elif ext in (".md", ".markdown"):
            return cls.parse_md(path)
        else:
            raise ValueError(f"Unsupported file extension '{ext}' for file: {path.name}")
