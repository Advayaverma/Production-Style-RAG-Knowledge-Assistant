import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field

class EvaluationQuery(BaseModel):
    """Schema for a single evaluation query test case."""
    query_id: str = Field(..., description="Unique query test case identifier.")
    query: str = Field(..., description="The query string to evaluate.")
    relevant_docs: List[str] = Field(
        ...,
        description="List of target document names or chunk IDs that contain relevant answers."
    )
    relevance_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Optional mapping of doc_id to graded relevance score (e.g., 1.0 for partial, 3.0 for exact)."
    )
    category: str = Field(
        default="general",
        description="Query category (e.g., 'semantic', 'keyword', 'acronym', 'distractor', 'definition')."
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional query metadata or notes."
    )

    def get_relevance_map(self) -> Dict[str, float]:
        """Returns the relevance score dictionary, defaulting binary items to 1.0."""
        if self.relevance_scores:
            return self.relevance_scores
        return {doc_id: 1.0 for doc_id in self.relevant_docs}


class EvaluationDataset(BaseModel):
    """Container for a collection of evaluation benchmark queries."""
    name: str = Field("RAG Retrieval Benchmark", description="Name of the benchmark dataset.")
    description: str = Field("", description="Description of the dataset domain and objectives.")
    queries: List[EvaluationQuery] = Field(default_factory=list, description="List of evaluation queries.")

    def __len__(self) -> int:
        return len(self.queries)

    def __iter__(self):
        return iter(self.queries)

    def __getitem__(self, idx: int) -> EvaluationQuery:
        return self.queries[idx]

    def add_query(self, query: EvaluationQuery):
        """Adds an evaluation query to the dataset."""
        self.queries.append(query)

    def save(self, filepath: Union[str, Path]):
        """Saves the evaluation dataset to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "EvaluationDataset":
        """Loads an evaluation dataset from a JSON file."""
        path = Path(filepath)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.model_validate(data)

    @classmethod
    def create_sample_dataset(cls) -> "EvaluationDataset":
        """Creates a rich, diverse sample benchmark dataset with multiple query categories."""
        sample_queries = [
            EvaluationQuery(
                query_id="q1_semantic",
                query="How does photosynthesis convert sunlight into chemical energy?",
                relevant_docs=["biology_fundamentals.txt"],
                relevance_scores={"biology_fundamentals.txt": 3.0, "plant_physiology.txt": 1.0},
                category="semantic",
                metadata={"difficulty": "easy", "expected_winner": "dense"}
            ),
            EvaluationQuery(
                query_id="q2_keyword_code",
                query="What causes error ERR-8092-B in the network gateway?",
                relevant_docs=["network_troubleshooting.txt"],
                relevance_scores={"network_troubleshooting.txt": 3.0},
                category="keyword",
                metadata={"difficulty": "medium", "expected_winner": "sparse"}
            ),
            EvaluationQuery(
                query_id="q3_acronym",
                query="Explain RRF fusion constant k in hybrid search",
                relevant_docs=["ir_search_algorithms.txt"],
                relevance_scores={"ir_search_algorithms.txt": 3.0},
                category="acronym",
                metadata={"difficulty": "hard", "expected_winner": "hybrid"}
            ),
            EvaluationQuery(
                query_id="q4_definition",
                query="What is the difference between IndexFlatIP and IndexIVFFlat in FAISS?",
                relevant_docs=["faiss_architecture_guide.txt"],
                relevance_scores={"faiss_architecture_guide.txt": 3.0, "vector_indices_overview.txt": 2.0},
                category="definition",
                metadata={"difficulty": "medium", "expected_winner": "hybrid_reranked"}
            ),
            EvaluationQuery(
                query_id="q5_nuanced",
                query="How does cross-encoder attention differ from bi-encoder dual encoders?",
                relevant_docs=["reranking_mechanisms.txt"],
                relevance_scores={"reranking_mechanisms.txt": 3.0, "transformer_embeddings.txt": 1.0},
                category="nuanced",
                metadata={"difficulty": "hard", "expected_winner": "hybrid_reranked"}
            ),
            EvaluationQuery(
                query_id="q6_distractor",
                query="Mitigating hallucinations in grounded RAG generation prompts",
                relevant_docs=["rag_prompt_engineering.txt"],
                relevance_scores={"rag_prompt_engineering.txt": 3.0, "llm_grounding_safety.txt": 2.0},
                category="distractor",
                metadata={"difficulty": "medium", "expected_winner": "hybrid"}
            ),
            EvaluationQuery(
                query_id="q7_database_comparison",
                query="Comparison of PostgreSQL WAL replication versus MongoDB replica sets",
                relevant_docs=["database_replication_models.txt"],
                relevance_scores={"database_replication_models.txt": 3.0},
                category="comparison",
                metadata={"difficulty": "medium", "expected_winner": "dense"}
            ),
            EvaluationQuery(
                query_id="q8_dense_vector_dim",
                query="384-dimensional vector space normalization with L2 inner product",
                relevant_docs=["faiss_architecture_guide.txt"],
                relevance_scores={"faiss_architecture_guide.txt": 3.0, "vector_indices_overview.txt": 1.0},
                category="keyword",
                metadata={"difficulty": "hard", "expected_winner": "hybrid"}
            )
        ]
        
        return cls(
            name="RAG System Core Benchmark Dataset",
            description="Comprehensive golden test set evaluating dense semantic, sparse keyword, acronym, and cross-encoder capabilities.",
            queries=sample_queries
        )
