import React, { useState, useEffect } from 'react';
import { 
  BarChart2, 
  Play, 
  Trophy, 
  Award, 
  CheckCircle2, 
  Sliders, 
  RefreshCw, 
  Layers, 
  Zap,
  Calculator,
  ChevronRight,
  TrendingUp
} from 'lucide-react';
import { api } from '../../api/client';

export default function EvaluationStudio() {
  const [isRunning, setIsRunning] = useState(false);
  const [benchmarkResult, setBenchmarkResult] = useState(null);
  const [error, setError] = useState(null);

  // Benchmark Options
  const [topK, setTopK] = useState(10);
  const [rerankCandidatesK, setRerankCandidatesK] = useState(20);
  const [alpha, setAlpha] = useState(0.5);
  const [selectedStrategies, setSelectedStrategies] = useState([
    'dense',
    'sparse_bm25',
    'hybrid_rrf',
    'hybrid_weighted',
    'dense_reranked',
    'sparse_reranked',
    'hybrid_reranked'
  ]);

  // Single Query Playground State
  const [singleQuery, setSingleQuery] = useState('Gradient descent optimization');
  const [retrievedIds, setRetrievedIds] = useState('doc1, doc2, doc3, doc4, doc5');
  const [relevantIds, setRelevantIds] = useState('doc1, doc3');
  const [singleMetrics, setSingleMetrics] = useState(null);
  const [isCalculatingSingle, setIsCalculatingSingle] = useState(false);

  const availableStrategies = [
    { id: 'dense', label: 'Dense (FAISS only)' },
    { id: 'sparse_bm25', label: 'Sparse (BM25 only)' },
    { id: 'hybrid_rrf', label: 'Hybrid (RRF Fusion)' },
    { id: 'hybrid_weighted', label: 'Hybrid (Weighted Alpha)' },
    { id: 'dense_reranked', label: 'Dense + Reranked' },
    { id: 'sparse_reranked', label: 'Sparse + Reranked' },
    { id: 'hybrid_reranked', label: 'Hybrid + Reranked (Full Pipeline)' },
  ];

  const toggleStrategy = (id) => {
    if (selectedStrategies.includes(id)) {
      if (selectedStrategies.length > 1) {
        setSelectedStrategies(selectedStrategies.filter(s => s !== id));
      }
    } else {
      setSelectedStrategies([...selectedStrategies, id]);
    }
  };

  const handleRunBenchmark = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const response = await api.evaluation.runBenchmark({
        strategies: selectedStrategies,
        topK,
        kList: [1, 3, 5, 10],
        alpha,
        rerankCandidatesK,
      });
      setBenchmarkResult(response);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsRunning(false);
    }
  };

  const handleCalculateSingle = async () => {
    setIsCalculatingSingle(true);
    try {
      const retList = retrievedIds.split(',').map(s => s.trim()).filter(Boolean);
      const relList = relevantIds.split(',').map(s => s.trim()).filter(Boolean);

      const res = await api.evaluation.calculateMetrics({
        queryId: 'q_custom',
        query: singleQuery,
        retrievedIds: retList,
        relevantIds: relList,
        kList: [1, 3, 5, 10],
      });
      setSingleMetrics(res);
    } catch (err) {
      alert(`Metric calculation error: ${err.message}`);
    } finally {
      setIsCalculatingSingle(false);
    }
  };

  // Find best performing strategy by NDCG@5
  const getBestStrategy = () => {
    if (!benchmarkResult?.summaries) return null;
    let bestName = null;
    let maxNdcg = -1;

    for (const [name, data] of Object.entries(benchmarkResult.summaries)) {
      const ndcg5 = data.mean_ndcg?.['5'] ?? data.mean_ndcg?.['10'] ?? 0;
      if (ndcg5 > maxNdcg) {
        maxNdcg = ndcg5;
        bestName = name;
      }
    }
    return { name: bestName, score: maxNdcg };
  };

  const bestStrategy = getBestStrategy();

  return (
    <div style={{
      maxWidth: '1440px',
      margin: '0 auto',
      padding: '24px',
      display: 'flex',
      flexDirection: 'column',
      gap: '24px',
    }}>
      {/* Benchmark Control Panel Header */}
      <div className="glass-panel" style={{ padding: '24px' }}>
        <div style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '16px',
          borderBottom: '1px solid var(--border-subtle)',
          paddingBottom: '16px',
          marginBottom: '16px',
        }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <BarChart2 size={22} style={{ color: 'var(--accent-primary)' }} />
              <h2 style={{ fontSize: '1.25rem', fontWeight: 800 }}>
                Information Retrieval (IR) Benchmark Suite
              </h2>
            </div>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: '4px' }}>
              Evaluate and compare <strong>Recall@K</strong>, <strong>Precision@K</strong>, <strong>MRR@K</strong>, <strong>NDCG@K</strong>, <strong>MAP@K</strong>, and query latency across all retrieval pipelines.
            </p>
          </div>

          <button
            onClick={handleRunBenchmark}
            disabled={isRunning}
            className="btn btn-primary btn-lg"
          >
            {isRunning ? (
              <>
                <RefreshCw size={18} className="spin-slow" />
                <span>Running Benchmark Suite...</span>
              </>
            ) : (
              <>
                <Play size={18} />
                <span>Run Benchmark Evaluation</span>
              </>
            )}
          </button>
        </div>

        {/* Strategy Toggles */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
            Select Strategies to Benchmark:
          </span>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
            {availableStrategies.map((s) => {
              const isSelected = selectedStrategies.includes(s.id);
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => toggleStrategy(s.id)}
                  style={{
                    padding: '6px 12px',
                    borderRadius: 'var(--radius-full)',
                    fontSize: '0.78rem',
                    fontWeight: isSelected ? 600 : 400,
                    background: isSelected ? 'rgba(99, 102, 241, 0.25)' : 'rgba(255, 255, 255, 0.04)',
                    color: isSelected ? '#ffffff' : 'var(--text-muted)',
                    border: isSelected ? '1px solid var(--accent-primary)' : '1px solid var(--border-subtle)',
                    cursor: 'pointer',
                    transition: 'all 0.15s ease',
                  }}
                >
                  {isSelected ? '✓ ' : '+ '} {s.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Error Feedback */}
      {error && (
        <div style={{
          padding: '14px 18px',
          borderRadius: 'var(--radius-md)',
          background: 'rgba(244, 63, 94, 0.12)',
          border: '1px solid rgba(244, 63, 94, 0.3)',
          color: '#fda4af',
          fontSize: '0.88rem',
        }}>
          ⚠️ {error}
        </div>
      )}

      {/* Benchmark Results Display */}
      {benchmarkResult && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} className="animate-fade-in">
          {/* Winner and Head to Head Cards */}
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
            gap: '16px',
          }}>
            {/* Top Performing Strategy Card */}
            {bestStrategy && (
              <div className="glass-panel-glow" style={{ padding: '20px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--accent-amber)', marginBottom: '8px' }}>
                  <Trophy size={20} />
                  <span style={{ fontSize: '0.8rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                    Top Performing Strategy
                  </span>
                </div>
                <div style={{ fontSize: '1.3rem', fontWeight: 800, color: 'var(--text-primary)', textTransform: 'capitalize' }}>
                  {bestStrategy.name.replace(/_/g, ' ')}
                </div>
                <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                  Highest Ranking Quality with NDCG@5: <strong style={{ color: 'var(--accent-emerald)' }}>{(bestStrategy.score).toFixed(4)}</strong>
                </div>
              </div>
            )}

            {/* Head to Head Comparison */}
            {benchmarkResult.comparison_versus_dense && (
              <div className="glass-panel" style={{ padding: '20px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--accent-cyan)', marginBottom: '8px' }}>
                  <TrendingUp size={20} />
                  <span style={{ fontSize: '0.8rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                    Head-to-Head vs Dense Baseline
                  </span>
                </div>
                <div style={{ display: 'flex', gap: '16px', marginTop: '10px' }}>
                  <div>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Wins</span>
                    <div style={{ fontSize: '1.2rem', fontWeight: 700, color: 'var(--accent-emerald)' }}>
                      {benchmarkResult.comparison_versus_dense.wins_a}
                    </div>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Ties</span>
                    <div style={{ fontSize: '1.2rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
                      {benchmarkResult.comparison_versus_dense.ties}
                    </div>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Losses</span>
                    <div style={{ fontSize: '1.2rem', fontWeight: 700, color: 'var(--accent-rose)' }}>
                      {benchmarkResult.comparison_versus_dense.wins_b}
                    </div>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Relative Lift</span>
                    <div style={{ fontSize: '1.2rem', fontWeight: 700, color: 'var(--accent-cyan)' }}>
                      {benchmarkResult.comparison_versus_dense.relative_improvement_pct >= 0 ? '+' : ''}
                      {benchmarkResult.comparison_versus_dense.relative_improvement_pct.toFixed(1)}%
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Strategy Benchmark Matrix Table */}
          <div className="glass-panel" style={{ overflow: 'hidden' }}>
            <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border-subtle)' }}>
              <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>
                Aggregated Strategy Comparison Matrix ({benchmarkResult.total_queries} Test Queries)
              </h3>
            </div>
            <table className="custom-table">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>NDCG@5</th>
                  <th>MRR@5</th>
                  <th>Recall@5</th>
                  <th>Precision@5</th>
                  <th>MAP@5</th>
                  <th>Mean Latency</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(benchmarkResult.summaries).map(([stratName, sData]) => {
                  const isWinner = stratName === bestStrategy?.name;
                  return (
                    <tr key={stratName} style={{ background: isWinner ? 'rgba(99, 102, 241, 0.08)' : 'transparent' }}>
                      <td style={{ fontWeight: 700, color: isWinner ? 'var(--accent-cyan)' : 'var(--text-primary)' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          {isWinner && <Award size={16} style={{ color: 'var(--accent-amber)' }} />}
                          <span>{stratName.replace(/_/g, ' ').toUpperCase()}</span>
                        </div>
                      </td>
                      <td style={{ fontWeight: 600, color: 'var(--accent-emerald)' }}>
                        {(sData.mean_ndcg?.['5'] ?? 0).toFixed(4)}
                      </td>
                      <td>{(sData.mean_mrr?.['5'] ?? 0).toFixed(4)}</td>
                      <td>{(sData.mean_recall?.['5'] ?? 0).toFixed(4)}</td>
                      <td>{(sData.mean_precision?.['5'] ?? 0).toFixed(4)}</td>
                      <td>{(sData.mean_map?.['5'] ?? 0).toFixed(4)}</td>
                      <td style={{ color: 'var(--text-muted)' }}>
                        {(sData.mean_latency_ms ?? 0).toFixed(2)} ms
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Interactive Single-Query IR Metric Playground */}
      <div className="glass-panel" style={{ padding: '24px' }}>
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '8px',
          borderBottom: '1px solid var(--border-subtle)',
          paddingBottom: '12px',
          marginBottom: '18px',
        }}>
          <Calculator size={18} style={{ color: 'var(--accent-cyan)' }} />
          <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>Single-Query Metric Calculator</h3>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '16px' }}>
          <div>
            <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', display: 'block', marginBottom: '6px' }}>
              Test Query
            </label>
            <input
              type="text"
              value={singleQuery}
              onChange={(e) => setSingleQuery(e.target.value)}
            />
          </div>

          <div>
            <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', display: 'block', marginBottom: '6px' }}>
              Retrieved Document IDs (ranked order, comma-separated)
            </label>
            <input
              type="text"
              value={retrievedIds}
              onChange={(e) => setRetrievedIds(e.target.value)}
            />
          </div>

          <div>
            <label style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', display: 'block', marginBottom: '6px' }}>
              Ground Truth Relevant Document IDs (comma-separated)
            </label>
            <input
              type="text"
              value={relevantIds}
              onChange={(e) => setRelevantIds(e.target.value)}
            />
          </div>
        </div>

        <div style={{ marginTop: '16px', display: 'flex', alignItems: 'center', gap: '12px' }}>
          <button
            onClick={handleCalculateSingle}
            disabled={isCalculatingSingle}
            className="btn btn-secondary btn-sm"
          >
            <Calculator size={14} />
            <span>Calculate Query Metrics</span>
          </button>
        </div>

        {singleMetrics && (
          <div style={{
            marginTop: '16px',
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))',
            gap: '12px',
          }} className="animate-fade-in">
            <div className="stat-card" style={{ padding: '12px' }}>
              <span className="label">Recall@5</span>
              <span className="value" style={{ fontSize: '1.2rem', color: 'var(--accent-cyan)' }}>
                {(singleMetrics.recall?.['5'] ?? 0).toFixed(3)}
              </span>
            </div>
            <div className="stat-card" style={{ padding: '12px' }}>
              <span className="label">Precision@5</span>
              <span className="value" style={{ fontSize: '1.2rem', color: 'var(--accent-emerald)' }}>
                {(singleMetrics.precision?.['5'] ?? 0).toFixed(3)}
              </span>
            </div>
            <div className="stat-card" style={{ padding: '12px' }}>
              <span className="label">Hit Rate@5</span>
              <span className="value" style={{ fontSize: '1.2rem', color: 'var(--accent-amber)' }}>
                {(singleMetrics.hit_rate?.['5'] ?? 0).toFixed(3)}
              </span>
            </div>
            <div className="stat-card" style={{ padding: '12px' }}>
              <span className="label">MRR@5</span>
              <span className="value" style={{ fontSize: '1.2rem', color: 'var(--accent-violet)' }}>
                {(singleMetrics.mrr?.['5'] ?? 0).toFixed(3)}
              </span>
            </div>
            <div className="stat-card" style={{ padding: '12px' }}>
              <span className="label">NDCG@5</span>
              <span className="value" style={{ fontSize: '1.2rem', color: 'var(--accent-primary)' }}>
                {(singleMetrics.ndcg?.['5'] ?? 0).toFixed(3)}
              </span>
            </div>
            <div className="stat-card" style={{ padding: '12px' }}>
              <span className="label">MAP@5</span>
              <span className="value" style={{ fontSize: '1.2rem', color: '#cbd5e1' }}>
                {(singleMetrics.map?.['5'] ?? 0).toFixed(3)}
              </span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
