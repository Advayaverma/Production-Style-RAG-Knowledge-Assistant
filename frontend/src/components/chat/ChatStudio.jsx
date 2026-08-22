import React, { useState, useRef, useEffect } from 'react';
import { 
  Send, 
  Sparkles, 
  Sliders, 
  Zap, 
  ShieldCheck, 
  FileText, 
  Clock, 
  Copy, 
  Check, 
  RefreshCw, 
  ChevronDown, 
  ChevronUp, 
  Database,
  Layers,
  HelpCircle,
  BookOpen
} from 'lucide-react';
import { api } from '../../api/client';

export default function ChatStudio({ onCacheUpdated }) {
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState([
    {
      id: 'welcome',
      role: 'assistant',
      content: "Hello! I'm your **Production RAG Knowledge Assistant**.\n\nAsk me any question based on your uploaded documents. I combine **dense semantic vector search (FAISS)**, **sparse keyword search (BM25)**, **Cross-Encoder reranking**, and **two-tier semantic caching** to deliver grounded answers with precise source citations.",
      sources: [],
      telemetry: null,
      timestamp: new Date().toLocaleTimeString(),
    }
  ]);
  const [isLoading, setIsLoading] = useState(false);
  const [copiedId, setCopiedId] = useState(null);
  const [expandedSources, setExpandedSources] = useState({});

  // Retrieval Settings State
  const [showSettings, setShowSettings] = useState(true);
  const [mode, setMode] = useState('hybrid'); // 'hybrid', 'dense', 'sparse'
  const [fusionStrategy, setFusionStrategy] = useState('rrf'); // 'rrf', 'weighted'
  const [alpha, setAlpha] = useState(0.5);
  const [topK, setTopK] = useState(5);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.0);
  const [rerank, setRerank] = useState(true);
  const [rerankCandidatesK, setRerankCandidatesK] = useState(20);
  const [useCache, setUseCache] = useState(true);
  const [cacheThreshold, setCacheThreshold] = useState(0.90);

  const messagesEndRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const handleCopy = (id, text) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const toggleSources = (msgId) => {
    setExpandedSources(prev => ({ ...prev, [msgId]: !prev[msgId] }));
  };

  const handleSubmit = async (e) => {
    e?.preventDefault();
    const cleanQuery = query.trim();
    if (!cleanQuery || isLoading) return;

    const userMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: cleanQuery,
      timestamp: new Date().toLocaleTimeString(),
    };

    setMessages(prev => [...prev, userMessage]);
    setQuery('');
    setIsLoading(true);

    try {
      const response = await api.chat.query({
        query: cleanQuery,
        topK,
        mode,
        fusionStrategy,
        alpha,
        similarityThreshold,
        rerank,
        rerankCandidatesK,
        useCache,
        cacheSimilarityThreshold: cacheThreshold,
      });

      const assistantMessage = {
        id: `assistant-${Date.now()}`,
        role: 'assistant',
        content: response.answer,
        sources: response.sources || [],
        telemetry: {
          cached: response.cached,
          cacheType: response.cache_type,
          cachedQuery: response.cached_query,
          cacheSimilarity: response.cache_similarity,
          latencyMs: response.latency_ms,
          mode,
          rerank,
        },
        timestamp: new Date().toLocaleTimeString(),
      };

      setMessages(prev => [...prev, assistantMessage]);
      if (onCacheUpdated) onCacheUpdated();
    } catch (err) {
      const errorMessage = {
        id: `err-${Date.now()}`,
        role: 'assistant',
        content: `⚠️ **Error processing query:** ${err.message}`,
        sources: [],
        telemetry: null,
        isError: true,
        timestamp: new Date().toLocaleTimeString(),
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  const samplePrompts = [
    "What is the main topic covered in the uploaded document?",
    "Explain the key algorithms and formulas mentioned.",
    "Summarize the conclusions and recommended next steps.",
  ];

  return (
    <div style={{
      display: 'grid',
      gridTemplateColumns: showSettings ? '1fr 340px' : '1fr',
      gap: '24px',
      height: 'calc(100vh - 110px)',
      maxWidth: '1440px',
      margin: '0 auto',
      padding: '20px 24px',
    }}>
      {/* Main Chat Conversation Area */}
      <div style={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        position: 'relative',
      }} className="glass-panel">
        
        {/* Chat Header Bar */}
        <div style={{
          padding: '16px 20px',
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          background: 'rgba(15, 23, 42, 0.4)',
          borderTopLeftRadius: 'var(--radius-lg)',
          borderTopRightRadius: 'var(--radius-lg)',
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <div style={{
              width: '28px',
              height: '28px',
              borderRadius: '6px',
              background: 'rgba(99, 102, 241, 0.15)',
              color: 'var(--accent-primary)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}>
              <Sparkles size={16} />
            </div>
            <div>
              <div style={{ fontSize: '0.9rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                Grounded Conversation Stream
              </div>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                Mode: <span style={{ color: 'var(--accent-cyan)' }}>{mode.toUpperCase()}</span> | Reranker: <span style={{ color: rerank ? 'var(--accent-emerald)' : 'var(--text-muted)' }}>{rerank ? 'ON' : 'OFF'}</span> | Cache: <span style={{ color: useCache ? 'var(--accent-amber)' : 'var(--text-muted)' }}>{useCache ? 'ACTIVE' : 'OFF'}</span>
              </div>
            </div>
          </div>

          <button
            onClick={() => setShowSettings(!showSettings)}
            className="btn btn-secondary btn-sm"
            style={{ display: 'flex', alignItems: 'center', gap: '6px' }}
          >
            <Sliders size={14} />
            <span>{showSettings ? 'Hide Parameters' : 'Show Parameters'}</span>
          </button>
        </div>

        {/* Messages Stream Container */}
        <div style={{
          flex: 1,
          overflowY: 'auto',
          padding: '24px',
          display: 'flex',
          flexDirection: 'column',
          gap: '20px',
        }}>
          {messages.map((msg) => {
            const isUser = msg.role === 'user';
            const hasSources = msg.sources && msg.sources.length > 0;
            const isExpanded = expandedSources[msg.id] ?? false;

            return (
              <div
                key={msg.id}
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: isUser ? 'flex-end' : 'flex-start',
                  gap: '6px',
                }}
                className="animate-fade-in"
              >
                {/* Message Bubble Card */}
                <div style={{
                  maxWidth: isUser ? '80%' : '90%',
                  padding: '16px 20px',
                  borderRadius: isUser ? '16px 16px 4px 16px' : '16px 16px 16px 4px',
                  background: isUser 
                    ? 'linear-gradient(135deg, #4f46e5 0%, #4338ca 100%)' 
                    : msg.isError 
                      ? 'rgba(244, 63, 94, 0.1)' 
                      : 'rgba(30, 41, 59, 0.65)',
                  border: isUser 
                    ? '1px solid rgba(255, 255, 255, 0.15)' 
                    : msg.isError 
                      ? '1px solid rgba(244, 63, 94, 0.3)' 
                      : '1px solid var(--border-medium)',
                  boxShadow: 'var(--shadow-card)',
                  color: isUser ? '#ffffff' : 'var(--text-primary)',
                  fontSize: '0.92rem',
                  lineHeight: '1.6',
                  whiteSpace: 'pre-wrap',
                }}>
                  {msg.content}
                </div>

                {/* Assistant Message Telemetry & Citations Toolbar */}
                {!isUser && (
                  <div style={{
                    display: 'flex',
                    flexWrap: 'wrap',
                    alignItems: 'center',
                    gap: '8px',
                    fontSize: '0.75rem',
                    color: 'var(--text-muted)',
                    paddingLeft: '4px',
                  }}>
                    {/* Cache & Latency Telemetry Pill */}
                    {msg.telemetry && (
                      <>
                        {msg.telemetry.cached ? (
                          msg.telemetry.cacheType === 'exact' ? (
                            <span className="badge badge-emerald">
                              <Zap size={11} /> Tier 1 Exact Hit ({msg.telemetry.latencyMs}ms)
                            </span>
                          ) : (
                            <span className="badge badge-cyan">
                              <Zap size={11} /> Tier 2 Semantic Hit ({(msg.telemetry.cacheSimilarity * 100).toFixed(1)}% match, {msg.telemetry.latencyMs}ms)
                            </span>
                          )
                        ) : (
                          <span className="badge badge-muted">
                            <Clock size={11} /> Cold Execution ({msg.telemetry.latencyMs}ms)
                          </span>
                        )}
                      </>
                    )}

                    {/* Citations Pill / Dropdown Toggle */}
                    {hasSources && (
                      <button
                        onClick={() => toggleSources(msg.id)}
                        className="btn btn-secondary btn-sm"
                        style={{ padding: '2px 8px', fontSize: '0.72rem', height: '22px' }}
                      >
                        <BookOpen size={11} style={{ color: 'var(--accent-cyan)' }} />
                        <span>{msg.sources.length} {msg.sources.length === 1 ? 'Source Citation' : 'Source Citations'}</span>
                        {isExpanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                      </button>
                    )}

                    {/* Copy Button */}
                    <button
                      onClick={() => handleCopy(msg.id, msg.content)}
                      className="btn btn-secondary btn-sm"
                      style={{ padding: '2px 8px', fontSize: '0.72rem', height: '22px' }}
                    >
                      {copiedId === msg.id ? (
                        <>
                          <Check size={11} style={{ color: 'var(--accent-emerald)' }} />
                          <span style={{ color: 'var(--accent-emerald)' }}>Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy size={11} />
                          <span>Copy</span>
                        </>
                      )}
                    </button>

                    <span style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>
                      {msg.timestamp}
                    </span>
                  </div>
                )}

                {/* Expandable Citations Drawer */}
                {!isUser && hasSources && isExpanded && (
                  <div style={{
                    width: '100%',
                    maxWidth: '90%',
                    marginTop: '8px',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '8px',
                  }} className="animate-fade-in">
                    {msg.sources.map((source, sIdx) => (
                      <div
                        key={sIdx}
                        style={{
                          background: 'rgba(15, 23, 42, 0.9)',
                          border: '1px solid rgba(6, 182, 212, 0.25)',
                          borderRadius: 'var(--radius-md)',
                          padding: '12px 14px',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '6px',
                        }}
                      >
                        <div style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          borderBottom: '1px solid var(--border-subtle)',
                          paddingBottom: '6px',
                        }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '0.8rem', fontWeight: 600, color: 'var(--accent-cyan)' }}>
                            <FileText size={13} />
                            <span>{source.document}</span>
                            <span className="badge badge-muted" style={{ fontSize: '0.65rem' }}>Page {source.page}</span>
                          </div>
                          <span style={{ fontSize: '0.7rem', color: 'var(--text-dim)' }}>
                            Citation #{sIdx + 1}
                          </span>
                        </div>
                        <div style={{
                          fontSize: '0.82rem',
                          color: 'var(--text-secondary)',
                          lineHeight: '1.45',
                          fontStyle: 'italic',
                          background: 'rgba(0, 0, 0, 0.2)',
                          padding: '8px 10px',
                          borderRadius: 'var(--radius-sm)',
                        }}>
                          "{source.text}"
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}

          {/* Loading Shimmer Indicator */}
          {isLoading && (
            <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: '12px',
              padding: '14px 18px',
              borderRadius: '16px 16px 16px 4px',
              background: 'rgba(30, 41, 59, 0.4)',
              border: '1px solid var(--border-subtle)',
              width: 'fit-content',
            }} className="animate-fade-in">
              <RefreshCw size={16} className="spin-slow" style={{ color: 'var(--accent-primary)' }} />
              <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
                <span style={{ fontSize: '0.85rem', fontWeight: 500, color: 'var(--text-primary)' }}>
                  Searching knowledge base & reranking passages...
                </span>
                <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                  Checking Tier 1/2 Cache ➔ Hybrid Retrieval (FAISS + BM25) ➔ Cross-Encoder Reranker
                </span>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Starter Prompts Suggestions (if only welcome message) */}
        {messages.length === 1 && (
          <div style={{ padding: '0 24px 12px 24px' }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '8px', fontWeight: 500 }}>
              💡 Quick Starter Questions:
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
              {samplePrompts.map((p, idx) => (
                <button
                  key={idx}
                  onClick={() => setQuery(p)}
                  className="btn btn-secondary btn-sm"
                  style={{ fontSize: '0.78rem', padding: '6px 12px', borderRadius: 'var(--radius-full)' }}
                >
                  {p}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Chat Input Bar Form */}
        <form onSubmit={handleSubmit} style={{
          padding: '16px 20px',
          borderTop: '1px solid var(--border-subtle)',
          background: 'rgba(15, 23, 42, 0.6)',
          borderBottomLeftRadius: 'var(--radius-lg)',
          borderBottomRightRadius: 'var(--radius-lg)',
          display: 'flex',
          gap: '12px',
          alignItems: 'center',
        }}>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Ask a question grounded in your documents..."
            disabled={isLoading}
            style={{
              flex: 1,
              padding: '12px 18px',
              fontSize: '0.92rem',
              borderRadius: 'var(--radius-full)',
              background: 'rgba(15, 23, 42, 0.9)',
            }}
          />
          <button
            type="submit"
            disabled={!query.trim() || isLoading}
            className="btn btn-primary"
            style={{
              width: '44px',
              height: '44px',
              borderRadius: '50%',
              padding: 0,
            }}
          >
            <Send size={18} />
          </button>
        </form>
      </div>

      {/* RAG Settings & Parameter Tuning Sidebar */}
      {showSettings && (
        <div style={{
          height: '100%',
          overflowY: 'auto',
          padding: '20px',
          display: 'flex',
          flexDirection: 'column',
          gap: '20px',
        }} className="glass-panel animate-fade-in">
          <div style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            borderBottom: '1px solid var(--border-subtle)',
            paddingBottom: '12px',
          }}>
            <Sliders size={18} style={{ color: 'var(--accent-primary)' }} />
            <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>RAG Tuning Studio</h3>
          </div>

          {/* 1. Retrieval Mode */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
            <label style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
              Retrieval Engine Mode
            </label>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '6px' }}>
              {[
                { id: 'hybrid', label: 'Hybrid' },
                { id: 'dense', label: 'Dense' },
                { id: 'sparse', label: 'Sparse' },
              ].map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMode(m.id)}
                  style={{
                    padding: '8px 4px',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.75rem',
                    fontWeight: mode === m.id ? 700 : 500,
                    background: mode === m.id ? 'var(--accent-primary)' : 'rgba(255, 255, 255, 0.05)',
                    color: mode === m.id ? '#ffffff' : 'var(--text-secondary)',
                    border: mode === m.id ? '1px solid var(--accent-primary)' : '1px solid var(--border-subtle)',
                    cursor: 'pointer',
                    transition: 'all 0.15s ease',
                  }}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {/* 2. Hybrid Fusion Strategy & Alpha (Only when mode === 'hybrid') */}
          {mode === 'hybrid' && (
            <div style={{
              background: 'rgba(99, 102, 241, 0.06)',
              border: '1px solid rgba(99, 102, 241, 0.2)',
              borderRadius: 'var(--radius-md)',
              padding: '12px',
              display: 'flex',
              flexDirection: 'column',
              gap: '12px',
            }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <label style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                  Fusion Strategy
                </label>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px' }}>
                  {[
                    { id: 'rrf', label: 'RRF (Rank)' },
                    { id: 'weighted', label: 'Weighted (Score)' },
                  ].map((f) => (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => setFusionStrategy(f.id)}
                      style={{
                        padding: '6px',
                        borderRadius: 'var(--radius-sm)',
                        fontSize: '0.72rem',
                        fontWeight: fusionStrategy === f.id ? 700 : 500,
                        background: fusionStrategy === f.id ? 'rgba(99, 102, 241, 0.3)' : 'transparent',
                        color: fusionStrategy === f.id ? 'var(--accent-cyan)' : 'var(--text-muted)',
                        border: fusionStrategy === f.id ? '1px solid var(--accent-cyan)' : '1px solid transparent',
                        cursor: 'pointer',
                      }}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>
              </div>

              {fusionStrategy === 'weighted' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem' }}>
                    <span style={{ color: 'var(--text-muted)' }}>Alpha Balance</span>
                    <span style={{ fontWeight: 600, color: 'var(--accent-cyan)' }}>{alpha.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min="0.0"
                    max="1.0"
                    step="0.05"
                    value={alpha}
                    onChange={(e) => setAlpha(parseFloat(e.target.value))}
                  />
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.65rem', color: 'var(--text-dim)' }}>
                    <span>0.0 (BM25 only)</span>
                    <span>1.0 (FAISS only)</span>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 3. Top-K Chunks */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem' }}>
              <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Top-K Context Chunks</span>
              <span style={{ fontWeight: 700, color: 'var(--text-primary)' }}>{topK}</span>
            </div>
            <input
              type="range"
              min="1"
              max="15"
              value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value))}
            />
          </div>

          {/* 4. Cross-Encoder Reranker Toggle & Candidates Pool */}
          <div style={{
            background: rerank ? 'rgba(16, 185, 129, 0.08)' : 'rgba(255, 255, 255, 0.02)',
            border: rerank ? '1px solid rgba(16, 185, 129, 0.3)' : '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-md)',
            padding: '12px',
            display: 'flex',
            flexDirection: 'column',
            gap: '10px',
          }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <div>
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Cross-Encoder Reranker
                </div>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                  ms-marco-MiniLM-L-6-v2
                </div>
              </div>
              <label className="toggle-switch">
                <input
                  type="checkbox"
                  checked={rerank}
                  onChange={(e) => setRerank(e.target.checked)}
                />
                <span className="toggle-slider" />
              </label>
            </div>

            {rerank && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Candidate Pool Size</span>
                  <span style={{ fontWeight: 600, color: 'var(--accent-emerald)' }}>{rerankCandidatesK}</span>
                </div>
                <input
                  type="range"
                  min="5"
                  max="50"
                  step="5"
                  value={rerankCandidatesK}
                  onChange={(e) => setRerankCandidatesK(parseInt(e.target.value))}
                />
              </div>
            )}
          </div>

          {/* 5. Semantic Cache Toggle & Threshold */}
          <div style={{
            background: useCache ? 'rgba(245, 158, 11, 0.08)' : 'rgba(255, 255, 255, 0.02)',
            border: useCache ? '1px solid rgba(245, 158, 11, 0.3)' : '1px solid var(--border-subtle)',
            borderRadius: 'var(--radius-md)',
            padding: '12px',
            display: 'flex',
            flexDirection: 'column',
            gap: '10px',
          }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <div>
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                  Two-Tier Semantic Cache
                </div>
                <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                  Tier 1 Exact + Tier 2 Vector Match
                </div>
              </div>
              <label className="toggle-switch">
                <input
                  type="checkbox"
                  checked={useCache}
                  onChange={(e) => setUseCache(e.target.checked)}
                />
                <span className="toggle-slider" />
              </label>
            </div>

            {useCache && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem' }}>
                  <span style={{ color: 'var(--text-muted)' }}>Semantic Match Threshold</span>
                  <span style={{ fontWeight: 600, color: 'var(--accent-amber)' }}>{cacheThreshold.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min="0.75"
                  max="0.99"
                  step="0.01"
                  value={cacheThreshold}
                  onChange={(e) => setCacheThreshold(parseFloat(e.target.value))}
                />
              </div>
            )}
          </div>

          {/* 6. Similarity Score Filter */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem' }}>
              <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Min Relevance Filter</span>
              <span style={{ fontWeight: 700, color: 'var(--text-primary)' }}>{similarityThreshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.0"
              max="0.9"
              step="0.05"
              value={similarityThreshold}
              onChange={(e) => setSimilarityThreshold(parseFloat(e.target.value))}
            />
            <div style={{ fontSize: '0.68rem', color: 'var(--text-dim)' }}>
              Filters low-confidence chunks to avoid hallucinations.
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
