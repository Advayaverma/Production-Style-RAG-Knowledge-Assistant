import React, { useState } from 'react';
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
  TrendingUp,
  Clock,
  Gauge,
  Sparkles
} from 'lucide-react';
import { api } from '../../api/client';

export default function EvaluationStudio() {
  const [activeSubTab, setActiveSubTab] = useState('benchmark'); // 'benchmark', 'latency', 'calculator'
  const [isRunning, setIsRunning] = useState(false);
  const [benchmarkResult, setBenchmarkResult] = useState(null);
  const [error, setError] = useState(null);

  // Benchmark Options
  const [topK, setTopK] = useState(5);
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
  const [retrievedIds, setRetrievedIds] = useState('optimization.txt, doc2, doc3, doc4, doc5');
  const [relevantIds, setRelevantIds] = useState('optimization.txt');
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

  const handleRunComprehensiveBenchmark = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const response = await api.evaluation.runComprehensiveBenchmark({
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
                In-Depth IR Benchmarking & Latency Evaluation Suite
              </h2>
            </div>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: '4px' }}>
              Deep multi-strategy benchmarking with <strong>P50, P90, P95, P99 latency percentiles</strong>, multi-archetype query sets, and cache speedup profiling.
            </p>
          </div>

          <div style={{ display: 'flex', gap: '10px' }}>
            <button
              onClick={handleRunComprehensiveBenchmark}
              disabled={isRunning}
              className="btn btn-primary btn-lg"
            >
              {isRunning ? (
                <>
                  <RefreshCw size={18} className="spin-slow" />
                  <span>Profiling Latencies & Metrics...</span>
                </>
              ) : (
                <>
                  <Play size={18} />
                  <span>Run In-Depth Benchmark Suite</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Strategy Toggles */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
            Selected Retrieval Strategies to Profile:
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

        {/* View Switcher Sub-tabs */}
        <div style={{ display: 'flex', gap: '8px', marginTop: '16px', borderTop: '1px solid var(--border-subtle)', paddingTop: '14px' }}>
          {[
            { id: 'benchmark', label: 'IR Metrics Matrix', icon: BarChart2 },
            { id: 'latency', label: 'Latency Percentiles (P50/P90/P95/P99)', icon: Clock },
            { id: 'calculator', label: 'Single-Query Calculator', icon: Calculator },
          ].map((tab) => {
            const Icon = tab.icon;
            const isActive = activeSubTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveSubTab(tab.id)}
                className={`btn btn-sm ${isActive ? 'btn-primary' : 'btn-secondary'}`}
              >
                <Icon size={14} />
                <span>{tab.label}</span>
              </button>
            );
          })}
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

      {/* Main Results Display */}
      {benchmarkResult && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }} className="animate-fade-in">
          {/* Top Highlight Cards: Best Strategy & Cache Speedup */}
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
            gap: '16px',
          }}>
            {/* Top Performing Strategy */}
            {bestStrategy && (
              <div className="glass-panel-glow" style={{ padding: '20px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--accent-amber)', marginBottom: '8px' }}>
                  <Trophy size={20} />
                  <span style={{ fontSize: '0.8rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                    Top Ranking Quality
                  </span>
                </div>
                <div style={{ fontSize: '1.25rem', fontWeight: 800, color: 'var(--text-primary)', textTransform: 'capitalize' }}>
                  {bestStrategy.name.replace(/_/g, ' ')}
                </div>
                <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                  Peak NDCG@5: <strong style={{ color: 'var(--accent-emerald)' }}>{(bestStrategy.score).toFixed(4)}</strong>
                </div>
              </div>
            )}

            {/* Cache Acceleration Card */}
            {benchmarkResult.cache_acceleration?.tested && (
              <div className="glass-panel" style={{ padding: '20px' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--accent-emerald)', marginBottom: '8px' }}>
                  <Zap size={20} />
                  <span style={{ fontSize: '0.8rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                    Cache Speedup Multiplier
                  </span>
                </div>
                <div style={{ display: 'flex', gap: '20px', marginTop: '6px' }}>
                  <div>
                    <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Tier 1 Exact Hit</span>
                    <div style={{ fontSize: '1.25rem', fontWeight: 800, color: 'var(--accent-emerald)' }}>
                      {benchmarkResult.cache_acceleration.tier1_speedup_factor}× faster
                    </div>
                    <span style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>
                      {benchmarkResult.cache_acceleration.tier1_exact_hit_mean_ms}ms avg
                    </span>
                  </div>
                  <div>
                    <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Tier 2 Semantic Hit</span>
                    <div style={{ fontSize: '1.25rem', fontWeight: 800, color: 'var(--accent-cyan)' }}>
                      {benchmarkResult.cache_acceleration.tier2_speedup_factor}× faster
                    </div>
                    <span style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>
                      {benchmarkResult.cache_acceleration.tier2_semantic_hit_mean_ms}ms avg
                    </span>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Tab 1: Main Strategy Matrix */}
          {activeSubTab === 'benchmark' && (
            <div className="glass-panel" style={{ overflow: 'hidden' }}>
              <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border-subtle)' }}>
                <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>
                  Multi-Strategy IR Quality Matrix ({benchmarkResult.total_queries} Queries)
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
                    const latMean = benchmarkResult.latency_percentiles?.[stratName]?.mean_ms ?? 0;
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
                          {latMean.toFixed(2)} ms
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Tab 2: Latency Percentiles Profile */}
          {activeSubTab === 'latency' && (
            <div className="glass-panel" style={{ overflow: 'hidden' }}>
              <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border-subtle)' }}>
                <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>
                  Latency Percentile Distribution (P50, P90, P95, P99)
                </h3>
              </div>
              <table className="custom-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>P50 Median (ms)</th>
                    <th>P90 (ms)</th>
                    <th>P95 (ms)</th>
                    <th>P99 (ms)</th>
                    <th>Min (ms)</th>
                    <th>Max (ms)</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(benchmarkResult.latency_percentiles || {}).map(([stratName, p]) => (
                    <tr key={stratName}>
                      <td style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                        {stratName.replace(/_/g, ' ').toUpperCase()}
                      </td>
                      <td style={{ fontWeight: 700, color: 'var(--accent-emerald)' }}>
                        {p.p50_ms.toFixed(2)} ms
                      </td>
                      <td style={{ color: 'var(--accent-cyan)' }}>{p.p90_ms.toFixed(2)} ms</td>
                      <td style={{ color: 'var(--accent-amber)' }}>{p.p95_ms.toFixed(2)} ms</td>
                      <td style={{ color: 'var(--accent-rose)' }}>{p.p99_ms.toFixed(2)} ms</td>
                      <td style={{ color: 'var(--text-dim)' }}>{p.min_ms.toFixed(2)} ms</td>
                      <td style={{ color: 'var(--text-dim)' }}>{p.max_ms.toFixed(2)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Tab 3: Interactive Single Query Metric Playground */}
      {activeSubTab === 'calculator' && (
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

          <div style={{ marginTop: '16px' }}>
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
      )}
    </div>
  );
}
