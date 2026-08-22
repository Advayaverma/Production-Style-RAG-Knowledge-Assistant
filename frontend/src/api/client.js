const API_BASE = '/api';

/**
 * Helper to handle JSON responses and error extraction
 */
async function handleResponse(response) {
  if (!response.ok) {
    let errorDetail = `Request failed with status ${response.status}`;
    try {
      const errorJson = await response.json();
      if (errorJson.detail) {
        errorDetail = typeof errorJson.detail === 'string' ? errorJson.detail : JSON.stringify(errorJson.detail);
      }
    } catch {
      // ignore json parse error
    }
    throw new Error(errorDetail);
  }
  return response.json();
}

export const api = {
  // System Health
  async getHealth() {
    const res = await fetch('/');
    return handleResponse(res);
  },

  // Document Management
  documents: {
    async getSummary() {
      const res = await fetch(`${API_BASE}/documents/summary`);
      return handleResponse(res);
    },

    async upload(file, { strategy = 'word', chunkSize = 300, overlap = 50 }) {
      const formData = new FormData();
      formData.append('file', file);
      const params = new URLSearchParams({
        strategy,
        chunk_size: chunkSize.toString(),
        overlap: overlap.toString(),
      });
      const res = await fetch(`${API_BASE}/documents/upload?${params.toString()}`, {
        method: 'POST',
        body: formData,
      });
      return handleResponse(res);
    },

    async delete(filename) {
      const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(filename)}`, {
        method: 'DELETE',
      });
      return handleResponse(res);
    },

    async reset() {
      const res = await fetch(`${API_BASE}/documents/reset`, {
        method: 'POST',
      });
      return handleResponse(res);
    },
  },

  // Chat & Query
  chat: {
    async query({
      query,
      topK = 5,
      mode = 'hybrid',
      fusionStrategy = 'rrf',
      alpha = 0.5,
      similarityThreshold = 0.0,
      rerank = false,
      rerankCandidatesK = 20,
      useCache = true,
      cacheSimilarityThreshold = null,
    }) {
      const payload = {
        query,
        top_k: topK,
        mode,
        fusion_strategy: fusionStrategy,
        alpha,
        similarity_threshold: similarityThreshold,
        rerank,
        rerank_candidates_k: rerankCandidatesK,
        use_cache: useCache,
        cache_similarity_threshold: cacheSimilarityThreshold,
      };

      const res = await fetch(`${API_BASE}/chat/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      return handleResponse(res);
    },
  },

  // Evaluation & Benchmark
  evaluation: {
    async getSampleDataset() {
      const res = await fetch(`${API_BASE}/evaluation/benchmark-sample`);
      return handleResponse(res);
    },

    async runBenchmark({
      queries = null,
      strategies = null,
      topK = 10,
      kList = [1, 3, 5, 10],
      alpha = 0.5,
      rerankCandidatesK = 20,
      matchKey = 'document',
    }) {
      const payload = {
        queries,
        strategies,
        top_k: topK,
        k_list: kList,
        alpha,
        rerank_candidates_k: rerankCandidatesK,
        match_key: matchKey,
      };

      const res = await fetch(`${API_BASE}/evaluation/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      return handleResponse(res);
    },

    async calculateMetrics({
      queryId = 'q1',
      query = 'sample query',
      retrievedIds,
      relevantIds = [],
      relevanceScores = {},
      kList = [1, 3, 5, 10],
    }) {
      const payload = {
        query_id: queryId,
        query,
        retrieved_ids: retrievedIds,
        relevant_ids: relevantIds,
        relevance_scores: relevanceScores,
        k_list: kList,
      };

      const res = await fetch(`${API_BASE}/evaluation/calculate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      return handleResponse(res);
    },

    async getArchetypes() {
      const res = await fetch(`${API_BASE}/evaluation/archetypes`);
      return handleResponse(res);
    },

    async runComprehensiveBenchmark({
      queries = null,
      strategies = null,
      topK = 5,
      kList = [1, 3, 5, 10],
      alpha = 0.5,
      rerankCandidatesK = 20,
      matchKey = 'document',
    }) {
      const payload = {
        queries,
        strategies,
        top_k: topK,
        k_list: kList,
        alpha,
        rerank_candidates_k: rerankCandidatesK,
        match_key: matchKey,
      };

      const res = await fetch(`${API_BASE}/evaluation/comprehensive-benchmark`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      return handleResponse(res);
    },
  },

  // Semantic Cache
  cache: {
    async getStats() {
      const res = await fetch(`${API_BASE}/cache/stats`);
      return handleResponse(res);
    },

    async getEntries(limit = 50) {
      const res = await fetch(`${API_BASE}/cache/entries?limit=${limit}`);
      return handleResponse(res);
    },

    async clear(resetStats = false) {
      const res = await fetch(`${API_BASE}/cache/clear?reset_stats=${resetStats}`, {
        method: 'POST',
      });
      return handleResponse(res);
    },

    async invalidate(documentName) {
      const res = await fetch(`${API_BASE}/cache/invalidate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ document_name: documentName }),
      });
      return handleResponse(res);
    },
  },
};
