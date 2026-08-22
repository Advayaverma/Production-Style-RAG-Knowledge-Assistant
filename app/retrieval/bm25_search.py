import os
import re
import json
import math
from typing import List, Dict, Any, Tuple
from collections import Counter, defaultdict

class BM25Index:
    """A sparse keyword retrieval index implementing the BM25Okapi scoring algorithm."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        """Initializes the BM25 index.
        
        Args:
            k1: BM25 term frequency saturation parameter (typically 1.2 to 2.0).
            b: BM25 document length normalization parameter (typically 0.75).
            epsilon: Minimum IDF floor factor to prevent negative IDF scores for frequent terms.
        """
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        
        # Corpus state
        self.corpus_size: int = 0
        self.avgdl: float = 0.0
        self.doc_lens: Dict[int, int] = {}
        
        # Mapping doc_id -> chunk metadata dict
        self.metadata: Dict[int, Dict[str, Any]] = {}
        
        # Inverted index: term -> list of (doc_id, term_frequency)
        self.inverted_index: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        
        # Document frequency: term -> number of documents containing term
        self.df: Dict[str, int] = defaultdict(int)
        
        # Precomputed IDF cache: term -> idf value
        self.idf: Dict[str, float] = {}
        
        self.current_id: int = 0

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Converts raw text into lowercased alphanumeric tokens.
        
        Args:
            text: Input string.
            
        Returns:
            A list of cleaned token strings.
        """
        if not text:
            return []
        # Matches alphanumeric tokens, preserving words, numbers, and identifiers
        return re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower())

    def _compute_idf(self):
        """Calculates and caches the Inverse Document Frequency (IDF) for all indexed terms."""
        self.idf.clear()
        if self.corpus_size == 0:
            return
            
        n = self.corpus_size
        negative_idfs = []
        
        for term, freq in self.df.items():
            # Standard Robertson-Spärck Jones IDF formula with + 1 smoothing
            idf_val = math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)
            self.idf[term] = idf_val
            if idf_val < 0:
                negative_idfs.append(term)
                
        # Handle negative IDFs by setting a small positive epsilon floor based on average IDF
        if self.idf:
            positive_idfs = [v for v in self.idf.values() if v > 0]
            avg_idf = sum(positive_idfs) / len(positive_idfs) if positive_idfs else 0.1
            floor_val = self.epsilon * avg_idf
            for term in negative_idfs:
                self.idf[term] = floor_val

    def add_chunks(self, chunks: List[Dict[str, Any]]):
        """Adds a list of chunks to the BM25 index and updates index statistics.
        
        Args:
            chunks: List of chunk metadata dictionaries, each containing at least a 'text' field.
        """
        if not chunks:
            return
            
        total_len_addition = 0
        
        for chunk in chunks:
            doc_id = self.current_id
            self.metadata[doc_id] = chunk
            
            text = chunk.get("text", "")
            tokens = self.tokenize(text)
            doc_len = len(tokens)
            self.doc_lens[doc_id] = doc_len
            total_len_addition += doc_len
            
            term_counts = Counter(tokens)
            for term, count in term_counts.items():
                self.inverted_index[term].append((doc_id, count))
                self.df[term] += 1
                
            self.current_id += 1
            self.corpus_size += 1

        # Recompute corpus average document length
        total_corpus_len = sum(self.doc_lens.values())
        self.avgdl = total_corpus_len / self.corpus_size if self.corpus_size > 0 else 0.0
        
        # Recompute IDF table
        self._compute_idf()

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """Searches the index using BM25Okapi scoring.
        
        Args:
            query: The user query string.
            top_k: Number of highest scoring chunks to return.
            
        Returns:
            A list of tuples: (chunk_metadata, bm25_score) sorted descending by score.
        """
        if self.corpus_size == 0 or not query.strip():
            return []
            
        tokens = self.tokenize(query)
        if not tokens:
            return []
            
        # Accumulate BM25 scores for matching documents
        scores: Dict[int, float] = defaultdict(float)
        query_term_counts = Counter(tokens)
        
        for term, q_tf in query_term_counts.items():
            if term not in self.inverted_index:
                continue
                
            idf_val = self.idf.get(term, 0.0)
            if idf_val <= 0:
                continue
                
            postings = self.inverted_index[term]
            for doc_id, tf in postings:
                doc_len = self.doc_lens.get(doc_id, self.avgdl)
                # BM25 term frequency saturation formula
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / (self.avgdl or 1.0)))
                term_score = idf_val * ((tf * (self.k1 + 1.0)) / (denom if denom != 0 else 1.0))
                scores[doc_id] += term_score

        if not scores:
            return []

        # Sort documents by score descending
        sorted_doc_ids = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        
        results = []
        for doc_id, score in sorted_doc_ids:
            chunk = self.metadata.get(doc_id)
            if chunk and score > 0:
                results.append((chunk, float(score)))
                
        return results

    def remove_document(self, filename: str) -> int:
        """Removes all chunks associated with a given document filename and rebuilds the BM25 index.
        
        Args:
            filename: Name of the document to remove.
            
        Returns:
            The number of removed chunks.
        """
        remaining_chunks = [chunk for chunk in self.metadata.values() if chunk.get("document") != filename]
        removed_count = len(self.metadata) - len(remaining_chunks)
        if removed_count == 0:
            return 0
            
        # Reset state and re-add remaining chunks
        self.corpus_size = 0
        self.avgdl = 0.0
        self.doc_lens = {}
        self.metadata = {}
        self.inverted_index = defaultdict(list)
        self.df = defaultdict(int)
        self.idf = {}
        self.current_id = 0
        
        if remaining_chunks:
            self.add_chunks(remaining_chunks)
            
        return removed_count

    def save(self, directory: str | os.PathLike):
        """Persists the BM25 index, vocabulary, statistics, and metadata to disk.
        
        Args:
            directory: Path to directory where BM25 index files will be saved.
        """
        dir_path = os.path.abspath(directory)
        os.makedirs(dir_path, exist_ok=True)
        
        index_file = os.path.join(dir_path, "bm25_index.json")
        
        # Serialize postings and state
        state = {
            "k1": self.k1,
            "b": self.b,
            "epsilon": self.epsilon,
            "corpus_size": self.corpus_size,
            "avgdl": self.avgdl,
            "current_id": self.current_id,
            "doc_lens": {str(k): v for k, v in self.doc_lens.items()},
            "df": self.df,
            "idf": self.idf,
            "inverted_index": {term: postings for term, postings in self.inverted_index.items()},
            "metadata": {str(k): v for k, v in self.metadata.items()}
        }
        
        with open(index_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, directory: str | os.PathLike) -> "BM25Index":
        """Loads a persisted BM25 index from disk.
        
        Args:
            directory: Directory containing bm25_index.json.
            
        Returns:
            An initialized and populated BM25Index instance.
        """
        dir_path = os.path.abspath(directory)
        index_file = os.path.join(dir_path, "bm25_index.json")
        
        if not os.path.exists(index_file):
            raise FileNotFoundError(f"BM25 index file not found in: {dir_path}")
            
        with open(index_file, "r", encoding="utf-8") as f:
            state = json.load(f)
            
        instance = cls(
            k1=state.get("k1", 1.5),
            b=state.get("b", 0.75),
            epsilon=state.get("epsilon", 0.25)
        )
        instance.corpus_size = state.get("corpus_size", 0)
        instance.avgdl = state.get("avgdl", 0.0)
        instance.current_id = state.get("current_id", 0)
        instance.doc_lens = {int(k): v for k, v in state.get("doc_lens", {}).items()}
        instance.df = defaultdict(int, state.get("df", {}))
        instance.idf = state.get("idf", {})
        instance.inverted_index = defaultdict(list, {
            term: [tuple(p) for p in postings]
            for term, postings in state.get("inverted_index", {}).items()
        })
        instance.metadata = {int(k): v for k, v in state.get("metadata", {}).items()}
        
        return instance
