import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from app.ingestion.parser import DocumentParser

def test_parse_txt(tmp_path):
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("Hello world text content.", encoding="utf-8")
    
    data = DocumentParser.parse_file(txt_file)
    assert len(data) == 1
    assert data[0]["text"] == "Hello world text content."
    assert data[0]["page"] == 1
    assert data[0]["document"] == "test.txt"

def test_parse_md(tmp_path):
    md_file = tmp_path / "test.md"
    md_file.write_text("# Markdown Title\nSome content here.", encoding="utf-8")
    
    data = DocumentParser.parse_file(md_file)
    assert len(data) == 1
    assert "Markdown Title" in data[0]["text"]
    assert data[0]["page"] == 1
    assert data[0]["document"] == "test.md"

@patch("app.ingestion.parser.PdfReader")
def test_parse_pdf(mock_pdf_reader, tmp_path):
    # Setup mock
    mock_page_1 = MagicMock()
    mock_page_1.extract_text.return_value = "Page 1 content."
    mock_page_2 = MagicMock()
    mock_page_2.extract_text.return_value = "Page 2 content."
    
    mock_reader_instance = MagicMock()
    mock_reader_instance.pages = [mock_page_1, mock_page_2]
    mock_pdf_reader.return_value = mock_reader_instance
    
    pdf_file = tmp_path / "test.pdf"
    # Create empty file so exists() check passes
    pdf_file.touch()
    
    data = DocumentParser.parse_file(pdf_file)
    assert len(data) == 2
    assert data[0]["text"] == "Page 1 content."
    assert data[0]["page"] == 1
    assert data[0]["document"] == "test.pdf"
    assert data[1]["text"] == "Page 2 content."
    assert data[1]["page"] == 2
    assert data[1]["document"] == "test.pdf"
