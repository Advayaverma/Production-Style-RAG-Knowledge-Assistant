import re
from typing import List, Dict, Any

class DocumentChunker:
    """Chunks documents using different strategies (character, word, sentence, paragraph)
    and configurable sizes and overlaps.
    """
    
    @staticmethod
    def split_into_sentences(text: str) -> List[str]:
        """Splits text into sentences using regular expressions."""
        # Split on sentence ending punctuation followed by space, avoiding abbreviations
        sentence_endings = re.compile(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|!)\s+')
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]

    @staticmethod
    def split_into_paragraphs(text: str) -> List[str]:
        """Splits text into paragraphs by double newlines."""
        paragraphs = text.split("\n\n")
        return [p.strip() for p in paragraphs if p.strip()]

    @classmethod
    def chunk_by_words(
        cls, 
        text: str, 
        chunk_size: int = 500, 
        overlap: int = 100
    ) -> List[str]:
        """Chunks text using a sliding window over whitespace-separated words."""
        words = text.split()
        if not words:
            return []
            
        chunks = []
        step = max(1, chunk_size - overlap)
        
        for i in range(0, len(words), step):
            chunk_words = words[i:i + chunk_size]
            chunks.append(" ".join(chunk_words))
            if i + chunk_size >= len(words):
                break
                
        return chunks

    @classmethod
    def chunk_by_characters(
        cls, 
        text: str, 
        chunk_size: int = 2000, 
        overlap: int = 400
    ) -> List[str]:
        """Chunks text using a sliding window of character length."""
        if not text:
            return []
            
        chunks = []
        step = max(1, chunk_size - overlap)
        
        for i in range(0, len(text), step):
            chunk_text = text[i:i + chunk_size]
            chunks.append(chunk_text)
            if i + chunk_size >= len(text):
                break
                
        return chunks

    @classmethod
    def chunk_by_sentences(
        cls, 
        text: str, 
        chunk_size: int = 500,  # Max words/tokens per chunk
        overlap: int = 100     # Word overlap (simulated by carrying over sentences)
    ) -> List[str]:
        """Chunks text by grouping sentences until they hit a max word limit,
        while maintaining some overlap.
        """
        sentences = cls.split_into_sentences(text)
        if not sentences:
            return []
            
        chunks = []
        current_chunk_sentences = []
        current_word_count = 0
        
        for sentence in sentences:
            sentence_words = len(sentence.split())
            if current_word_count + sentence_words > chunk_size and current_chunk_sentences:
                # Store current chunk
                chunks.append(" ".join(current_chunk_sentences))
                # Create overlap: carry over some sentences from the end of current_chunk
                overlap_sentences = []
                overlap_word_count = 0
                for s in reversed(current_chunk_sentences):
                    s_words = len(s.split())
                    if overlap_word_count + s_words <= overlap:
                        overlap_sentences.insert(0, s)
                        overlap_word_count += s_words
                    else:
                        break
                current_chunk_sentences = overlap_sentences
                current_word_count = overlap_word_count
                
            current_chunk_sentences.append(sentence)
            current_word_count += sentence_words
            
        if current_chunk_sentences:
            chunks.append(" ".join(current_chunk_sentences))
            
        return chunks

    @classmethod
    def chunk_by_paragraphs(
        cls, 
        text: str, 
        chunk_size: int = 500,  # Max words/tokens per chunk
        overlap: int = 100     # Word overlap
    ) -> List[str]:
        """Chunks text by grouping paragraphs until they hit a max word limit."""
        paragraphs = cls.split_into_paragraphs(text)
        if not paragraphs:
            return []
            
        chunks = []
        current_chunk_paras = []
        current_word_count = 0
        
        for para in paragraphs:
            para_words = len(para.split())
            if current_word_count + para_words > chunk_size and current_chunk_paras:
                chunks.append("\n\n".join(current_chunk_paras))
                # Simple overlap: carry over last paragraph if it fits overlap constraints
                overlap_paras = []
                overlap_word_count = 0
                for p in reversed(current_chunk_paras):
                    p_words = len(p.split())
                    if overlap_word_count + p_words <= overlap:
                        overlap_paras.insert(0, p)
                        overlap_word_count += p_words
                    else:
                        break
                current_chunk_paras = overlap_paras
                current_word_count = overlap_word_count
                
            current_chunk_paras.append(para)
            current_word_count += para_words
            
        if current_chunk_paras:
            chunks.append("\n\n".join(current_chunk_paras))
            
        return chunks

    @classmethod
    def chunk_pages(
        cls,
        pages_data: List[Dict[str, Any]],
        strategy: str = "word",
        chunk_size: int = 500,
        overlap: int = 100,
        start_chunk_id: int = 0
    ) -> List[Dict[str, Any]]:
        """Chunks a list of parsed pages and tracks metadata.
        
        Args:
            pages_data: List of dicts with keys: text, page, document
            strategy: 'word', 'character', 'sentence', 'paragraph'
            chunk_size: size metric based on strategy (character length or word count)
            overlap: overlap metric based on strategy
            start_chunk_id: starting ID for tracking chunks
            
        Returns:
            List of chunk dictionaries with metadata and sequential chunk_ids.
        """
        chunks_with_metadata = []
        chunk_id = start_chunk_id
        
        for page_data in pages_data:
            text = page_data["text"]
            page_num = page_data["page"]
            doc_name = page_data["document"]
            
            # Dispatch to appropriate chunking method
            if strategy == "word":
                page_chunks = cls.chunk_by_words(text, chunk_size, overlap)
            elif strategy == "character":
                page_chunks = cls.chunk_by_characters(text, chunk_size, overlap)
            elif strategy == "sentence":
                page_chunks = cls.chunk_by_sentences(text, chunk_size, overlap)
            elif strategy == "paragraph":
                page_chunks = cls.chunk_by_paragraphs(text, chunk_size, overlap)
            else:
                raise ValueError(f"Unknown chunking strategy: {strategy}")
                
            for chunk_text in page_chunks:
                # Only save non-empty chunks
                if chunk_text.strip():
                    chunks_with_metadata.append({
                        "chunk_id": chunk_id,
                        "text": chunk_text,
                        "document": doc_name,
                        "page": page_num
                    })
                    chunk_id += 1
                
        return chunks_with_metadata
