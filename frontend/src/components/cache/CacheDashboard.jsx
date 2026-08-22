import React, { useState, useEffect } from 'react';
import { 
  Zap, 
  Trash2, 
  RefreshCw, 
  ShieldCheck, 
  Clock, 
  Database, 
  Search, 
  CheckCircle2, 
  AlertCircle,
  FileX
} from 'lucide-react';
import { api } from '../../api/client';

export default function CacheDashboard({ cacheStats, onRefreshStats, isRefreshing }) {
  const [entries, setEntries] = useState([]);
  const [isLoadingEntries, setIsLoadingEntries] = useState(false);
  const [searchFilter, setSearchFilter] = useState('');
  const [invalDocName, setInvalDocName] = useState('');
  const [invalMessage, setInvalMessage] = useState(null);
  const [isInvalidating, setIsInvalidating] = useState(false);
  const [isClearing, setIsClearing] = useState(false);

  const fetchEntries = async () => {
    setIsLoadingEntries(true);
    try {
      const res = await api.cache.getEntries(100);
      setEntries(res.entries || []);
    } catch (err) {
      console.error('Failed to load cache entries:', err);
    } finally {
      setIsLoadingEntries(false);
    }
  };

  useEffect(() => {
    fetchEntries();
  }, []);

  const handleClearCache = async () => {
    if (!confirm('Are you sure you want to clear all semantic cache entries?')) return;
    setIsClearing(true);
    try {
      await api.cache.clear(false);
      onRefreshStats();
      fetchEntries();
    } catch (err) {
      alert(`Clear failed: ${err.message}`);
    } finally {
      setIsClearing(false);
    }
  };

  const handleInvalidateDocument = async (e) => {
    e.preventDefault();
    if (!invalDocName.trim() || isInvalidating) return;
    setIsInvalidating(true);
    setInvalMessage(null);
    try {
      const res = await api.cache.invalidate(invalDocName.trim());
      setInvalMessage({
        type: 'success',
        text: `Invalidated ${res.invalidated_count} cache queries referencing '${invalDocName.trim()}'.`,
      });
      setInvalDocName('');
      onRefreshStats();
      fetchEntries();
    } catch (err) {
      setInvalMessage({
        type: 'error',
        text: err.message,
      });
    } finally {
      setIsInvalidating(false);
    }
  };

  const filteredEntries = entries.filter(e => 
    e.query?.toLowerCase().includes(searchFilter.toLowerCase()) ||
    e.answer?.toLowerCase().includes(searchFilter.toLowerCase())
  );

  const hitRatioPercent = cacheStats?.hit_ratio ? (cacheStats.hit_ratio * 100).toFixed(1) : '0.0';

  return (
    <div style={{
      maxWidth: '1440px',
      margin: '0 auto',
      padding: '24px',
      display: 'flex',
      flexDirection: 'column',
      gap: '24px',
    }}>
      {/* Telemetry Stat Cards */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
        gap: '16px',
      }}>
        <div className="stat-card">
          <span className="label">Cache Hit Ratio</span>
          <span className="value" style={{ color: 'var(--accent-emerald)' }}>
            {hitRatioPercent}%
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            {cacheStats?.total_hits || 0} hits out of {cacheStats?.total_requests || 0} queries
          </span>
        </div>

        <div className="stat-card">
          <span className="label">Tier 1 Exact Matches</span>
          <span className="value" style={{ color: 'var(--accent-emerald)' }}>
            {cacheStats?.exact_hits || 0}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            O(1) exact hash match (&lt;1ms latency)
          </span>
        </div>

        <div className="stat-card">
          <span className="label">Tier 2 Semantic Matches</span>
          <span className="value" style={{ color: 'var(--accent-cyan)' }}>
            {cacheStats?.semantic_hits || 0}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            FAISS vector similarity (&lt;10ms latency)
          </span>
        </div>

        <div className="stat-card">
          <span className="label">Cold Misses</span>
          <span className="value" style={{ color: 'var(--text-muted)' }}>
            {cacheStats?.misses || 0}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Hybrid retriever + LLM generation
          </span>
        </div>

        <div className="stat-card">
          <span className="label">Active Cached Queries</span>
          <span className="value" style={{ color: 'var(--accent-amber)' }}>
            {cacheStats?.total_entries || 0} / {cacheStats?.max_entries || 1000}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            LRU capacity eviction & TTL protected
          </span>
        </div>
      </div>

      {/* Control Actions & Invalidation Bar */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: '1fr 340px',
        gap: '24px',
      }}>
        {/* Document Invalidation Form */}
        <div className="glass-panel" style={{ padding: '20px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '12px' }}>
            <FileX size={18} style={{ color: 'var(--accent-rose)' }} />
            <h3 style={{ fontSize: '0.95rem', fontWeight: 700 }}>Granular Document Cache Invalidation</h3>
          </div>
          <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '12px' }}>
            Invalidate only the cached query responses that cite a specific document when content updates:
          </p>
          <form onSubmit={handleInvalidateDocument} style={{ display: 'flex', gap: '10px' }}>
            <input
              type="text"
              placeholder="e.g. quarterly_report.pdf"
              value={invalDocName}
              onChange={(e) => setInvalDocName(e.target.value)}
              style={{ flex: 1 }}
            />
            <button
              type="submit"
              disabled={!invalDocName.trim() || isInvalidating}
              className="btn btn-secondary btn-sm"
              style={{ color: 'var(--accent-rose)', borderColor: 'rgba(244, 63, 94, 0.3)' }}
            >
              <Trash2 size={13} />
              <span>{isInvalidating ? 'Invalidating...' : 'Invalidate'}</span>
            </button>
          </form>

          {invalMessage && (
            <div style={{
              marginTop: '12px',
              padding: '10px 14px',
              borderRadius: 'var(--radius-sm)',
              fontSize: '0.82rem',
              background: invalMessage.type === 'success' ? 'rgba(16, 185, 129, 0.1)' : 'rgba(244, 63, 94, 0.1)',
              color: invalMessage.type === 'success' ? '#6ee7b7' : '#fda4af',
            }}>
              {invalMessage.text}
            </div>
          )}
        </div>

        {/* Global Cache Clear & Refresh */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '8px' }}>
              <Zap size={18} style={{ color: 'var(--accent-amber)' }} />
              <h3 style={{ fontSize: '0.95rem', fontWeight: 700 }}>Cache Maintenance</h3>
            </div>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              Flush all in-memory exact and semantic FAISS cache entries or refresh real-time telemetry stats.
            </p>
          </div>

          <div style={{ display: 'flex', gap: '10px', marginTop: '16px' }}>
            <button
              onClick={() => {
                onRefreshStats();
                fetchEntries();
              }}
              disabled={isRefreshing || isLoadingEntries}
              className="btn btn-secondary btn-sm"
              style={{ flex: 1 }}
            >
              <RefreshCw size={13} className={isRefreshing ? 'spin-slow' : ''} />
              <span>Refresh Stats</span>
            </button>

            <button
              onClick={handleClearCache}
              disabled={isClearing}
              className="btn btn-danger btn-sm"
              style={{ flex: 1 }}
            >
              <Trash2 size={13} />
              <span>{isClearing ? 'Clearing...' : 'Clear All'}</span>
            </button>
          </div>
        </div>
      </div>

      {/* Cached Entries Inspector Table */}
      <div className="glass-panel" style={{ overflow: 'hidden' }}>
        <div style={{
          padding: '16px 20px',
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '12px',
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Database size={18} style={{ color: 'var(--accent-cyan)' }} />
            <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>
              Live Cache Entries Inspector ({filteredEntries.length})
            </h3>
          </div>

          <div style={{ width: '280px', position: 'relative' }}>
            <input
              type="text"
              placeholder="Search cached queries & answers..."
              value={searchFilter}
              onChange={(e) => setSearchFilter(e.target.value)}
              style={{ padding: '6px 12px', fontSize: '0.8rem' }}
            />
          </div>
        </div>

        {filteredEntries.length === 0 ? (
          <div style={{ padding: '40px 20px', textAlign: 'center', color: 'var(--text-muted)' }}>
            <Zap size={36} style={{ margin: '0 auto 12px auto', opacity: 0.3 }} />
            <p style={{ fontSize: '0.9rem' }}>No cached queries found.</p>
            <p style={{ fontSize: '0.75rem', marginTop: '4px' }}>Execute questions in the Chat Studio with caching enabled to populate the cache.</p>
          </div>
        ) : (
          <table className="custom-table">
            <thead>
              <tr>
                <th>Cached Query</th>
                <th>Answer Snippet</th>
                <th>Sources Referenced</th>
                <th>Hits</th>
                <th>Timestamp</th>
              </tr>
            </thead>
            <tbody>
              {filteredEntries.map((entry, idx) => (
                <tr key={idx}>
                  <td style={{ fontWeight: 600, color: 'var(--text-primary)', maxWidth: '280px' }}>
                    {entry.query}
                  </td>
                  <td style={{ maxWidth: '400px', fontSize: '0.82rem', color: 'var(--text-secondary)' }}>
                    {entry.answer?.length > 140 ? entry.answer.slice(0, 140) + '...' : entry.answer}
                  </td>
                  <td>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px' }}>
                      {entry.sources?.slice(0, 2).map((s, sIdx) => (
                        <span key={sIdx} className="badge badge-cyan" style={{ fontSize: '0.65rem' }}>
                          {s.document} (p.{s.page})
                        </span>
                      ))}
                      {entry.sources?.length > 2 && (
                        <span className="badge badge-muted" style={{ fontSize: '0.65rem' }}>
                          +{entry.sources.length - 2} more
                        </span>
                      )}
                    </div>
                  </td>
                  <td>
                    <span className="badge badge-emerald">
                      {entry.access_count || 1}
                    </span>
                  </td>
                  <td style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    {new Date(entry.timestamp * 1000).toLocaleTimeString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
