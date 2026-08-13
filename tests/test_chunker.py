import pytest
from app.ingestion.chunker import DocumentChunker

def test_chunk_by_words():
    text = "one two three four five six seven eight nine ten"
    # size 5, overlap 2
    chunks = DocumentChunker.chunk_by_words(text, chunk_size=5, overlap=2)
    assert len(chunks) == 3
    assert chunks[0] == "one two three four five"
    assert chunks[1] == "four five six seven eight"
    assert chunks[2] == "seven eight nine ten"

def test_chunk_by_characters():
    text = "abcdefghij"
    # size 4, overlap 1
    chunks = DocumentChunker.chunk_by_characters(text, chunk_size=4, overlap=1)
    assert len(chunks) == 3
    assert chunks[0] == "abcd"
    assert chunks[1] == "defg"
    assert chunks[2] == "ghij"

def test_chunk_by_sentences():
    text = "First sentence. Second sentence! Third sentence? Fourth sentence."
    # Sentence 1: 2 words
    # Sentence 2: 2 words
    # Sentence 3: 2 words
    # Sentence 4: 2 words
    chunks = DocumentChunker.chunk_by_sentences(text, chunk_size=5, overlap=2)
    assert len(chunks) >= 2
    assert "First sentence." in chunks[0]
    assert "Second sentence!" in chunks[0]

def test_chunk_by_paragraphs():
    text = "Para 1.\n\nPara 2.\n\nPara 3."
    chunks = DocumentChunker.chunk_by_paragraphs(text, chunk_size=2, overlap=0)
    assert len(chunks) == 3
    assert chunks[0] == "Para 1."
    assert chunks[1] == "Para 2."
    assert chunks[2] == "Para 3."

def test_chunk_pages():
    pages_data = [
        {"text": "one two three four", "page": 1, "document": "test.txt"},
        {"text": "five six seven eight", "page": 2, "document": "test.txt"}
    ]
    chunks = DocumentChunker.chunk_pages(pages_data, strategy="word", chunk_size=3, overlap=1)
    assert len(chunks) == 4
    assert chunks[0]["chunk_id"] == 0
    assert chunks[0]["text"] == "one two three"
    assert chunks[0]["page"] == 1
    assert chunks[0]["document"] == "test.txt"
    
    assert chunks[1]["chunk_id"] == 1
    assert chunks[1]["text"] == "three four"
    assert chunks[1]["page"] == 1
    
    assert chunks[2]["chunk_id"] == 2
    assert chunks[2]["text"] == "five six seven"
    assert chunks[2]["page"] == 2
