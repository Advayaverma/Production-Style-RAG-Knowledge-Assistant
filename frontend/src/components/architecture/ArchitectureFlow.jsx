import React, { useState } from 'react';
import { 
  Cpu, 
  Zap, 
  Layers, 
  Database, 
  Sparkles, 
  ArrowRight, 
  ShieldCheck, 
  CheckCircle2, 
  Code, 
  FileText,
  Clock
} from 'lucide-react';

export default function ArchitectureFlow() {
  const [selectedStep, setSelectedStep] = useState(0);

  const steps = [
    {
      id: 'query',
      title: '1. User Query & Normalization',
      subtitle: 'Input sanitization & lowercase alphanumeric parsing',
      badge: 'Latency: ~0.1ms',
      badgeColor: 'badge-muted',
      icon: Code,
      details: 'The incoming user query is normalized (stripped of extra whitespace and punctuation) and passed to the two-tier Semantic Caching gateway.',
      specs: [
        { label: 'String Normalization', value: 'Case-insensitive whitespace compaction' },
        { label: 'Tokenization', value: 'Regex-based alphanumeric tokenizer' },
      ],
    },
    {
      id: 'tier1_cache',
      title: '2. Tier 1 Exact Hash Cache',
      subtitle: 'O(1) in-memory exact string match',
      badge: 'Hit Latency: < 1ms',
      badgeColor: 'badge-emerald',
      icon: Zap,
      details: 'Direct lookup against an LRU in-memory exact hash map. If an identical query was answered before expiration, the grounded answer and source citations return instantly.',
      specs: [
        { label: 'Lookup Time Complexity', value: 'O(1) Instant Hash Lookup' },
        { label: 'Storage Mechanism', value: 'In-memory dict with LRU order & TTL check' },
        { label: 'Payload', value: 'Full response + verified source citations' },
      ],
    },
    {
      id: 'tier2_cache',
      title: '3. Tier 2 FAISS Vector Semantic Cache',
      subtitle: 'Sub-10ms paraphrase & semantic vector similarity match',
      badge: 'Hit Latency: < 10ms',
      badgeColor: 'badge-cyan',
      icon: Sparkles,
      details: 'Computes a 384-d dense embedding for the query using all-MiniLM-L6-v2 and searches the FAISS cache index. If Cosine Similarity is above the configured threshold (default: >= 0.90), returns the cached answer.',
      specs: [
        { label: 'Embedding Dimension', value: '384 Float32 (all-MiniLM-L6-v2)' },
        { label: 'Index Structure', value: 'FAISS IndexFlatIP (Cosine Similarity)' },
        { label: 'Default Threshold', value: '0.90 Cosine Similarity Score' },
      ],
    },
    {
      id: 'hybrid_retriever',
      title: '4. Stage 1: Hybrid Retrieval Engine',
      subtitle: 'FAISS Dense Vectors + BM25 Sparse Inverted Index',
      badge: 'Latency: ~15-25ms',
      badgeColor: 'badge-indigo',
      icon: Database,
      details: 'Retrieves candidate passages simultaneously using FAISS (dense semantic understanding) and BM25Okapi (exact keyword match precision). Fuses candidates using Reciprocal Rank Fusion (RRF) or Alpha-Weighted Min-Max score fusion.',
      specs: [
        { label: 'Dense Search', value: 'FAISS IndexFlatIP (Normalized Cosine Similarity)' },
        { label: 'Sparse Search', value: 'BM25Okapi with k1=1.5, b=0.75, Robertson-Spärck Jones IDF' },
        { label: 'Fusion Strategies', value: 'Reciprocal Rank Fusion (RRF, k=60) & Alpha-Weighted Score' },
      ],
    },
    {
      id: 'reranker',
      title: '5. Stage 2: Cross-Encoder Reranker',
      subtitle: 'ms-marco-MiniLM-L-6-v2 full cross-attention',
      badge: 'Latency: ~30-50ms',
      badgeColor: 'badge-violet',
      icon: Layers,
      details: 'Feeds candidate query-passage pairs into a Cross-Encoder transformer model to calculate deep semantic relevance scores. Eliminates false positives and optimizes top-rank precision.',
      specs: [
        { label: 'Model Architecture', value: 'cross-encoder/ms-marco-MiniLM-L-6-v2' },
        { label: 'Candidate Pool', value: 'Top 20 candidates from Stage 1' },
        { label: 'Output', value: 'Calibrated precision scores for top-k selection' },
      ],
    },
    {
      id: 'grounding_llm',
      title: '6. Context Grounding & LLM Generation',
      subtitle: 'Gemini 1.5 Flash API with strict anti-hallucination prompt',
      badge: 'Latency: ~500-1200ms',
      badgeColor: 'badge-amber',
      icon: ShieldCheck,
      details: 'Structures retrieved passages into unambiguous context blocks labeled with document filename and page numbers. Sends to Google Gemini with grounding rules to produce factual, source-backed responses.',
      specs: [
        { label: 'Prompt Template', value: 'System Instruction + Grounded Context Blocks' },
        { label: 'LLM Client', value: 'Direct Google Gemini 1.5 Flash HTTP API' },
        { label: 'Citation Linking', value: 'Structured SourceCitation metadata objects' },
      ],
    },
  ];

  return (
    <div style={{
      maxWidth: '1440px',
      margin: '0 auto',
      padding: '24px',
      display: 'flex',
      flexDirection: 'column',
      gap: '24px',
    }}>
      {/* Title & Introduction */}
      <div className="glass-panel" style={{ padding: '24px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px' }}>
          <Cpu size={24} style={{ color: 'var(--accent-primary)' }} />
          <h2 style={{ fontSize: '1.25rem', fontWeight: 800 }}>
            Two-Stage Hybrid RAG & Semantic Cache Architecture
          </h2>
        </div>
        <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', maxWidth: '900px' }}>
          Explore the execution flow of the Production RAG Assistant. Click each pipeline phase to inspect its algorithms, data structures, and operational latency characteristics.
        </p>
      </div>

      {/* Interactive Flow Grid */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: '1fr 1fr',
        gap: '24px',
      }}>
        {/* Step Progression List */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          {steps.map((step, idx) => {
            const Icon = step.icon;
            const isSelected = selectedStep === idx;
            return (
              <div
                key={step.id}
                onClick={() => setSelectedStep(idx)}
                style={{
                  padding: '16px 20px',
                  borderRadius: 'var(--radius-md)',
                  background: isSelected ? 'rgba(99, 102, 241, 0.15)' : 'var(--bg-card)',
                  border: isSelected ? '1px solid var(--accent-primary)' : '1px solid var(--border-subtle)',
                  cursor: 'pointer',
                  transition: 'all 0.2s ease',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '12px',
                }}
                className="animate-fade-in"
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                  <div style={{
                    width: '36px',
                    height: '36px',
                    borderRadius: '8px',
                    background: isSelected ? 'var(--accent-primary)' : 'rgba(255, 255, 255, 0.05)',
                    color: '#ffffff',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}>
                    <Icon size={18} />
                  </div>
                  <div>
                    <div style={{ fontSize: '0.92rem', fontWeight: 700, color: isSelected ? '#ffffff' : 'var(--text-primary)' }}>
                      {step.title}
                    </div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      {step.subtitle}
                    </div>
                  </div>
                </div>

                <span className={`badge ${step.badgeColor}`}>
                  {step.badge}
                </span>
              </div>
            );
          })}
        </div>

        {/* Selected Step Detail Inspector Card */}
        <div className="glass-panel-glow" style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '18px' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '12px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <div style={{
                width: '32px',
                height: '32px',
                borderRadius: '8px',
                background: 'rgba(99, 102, 241, 0.2)',
                color: 'var(--accent-cyan)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}>
                <Cpu size={18} />
              </div>
              <h3 style={{ fontSize: '1.05rem', fontWeight: 700 }}>
                {steps[selectedStep].title}
              </h3>
            </div>
            <span className={`badge ${steps[selectedStep].badgeColor}`}>
              {steps[selectedStep].badge}
            </span>
          </div>

          <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: '1.6' }}>
            {steps[selectedStep].details}
          </p>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <h4 style={{ fontSize: '0.8rem', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-muted)' }}>
              Technical Specifications & Parameters
            </h4>
            {steps[selectedStep].specs.map((spec, sIdx) => (
              <div
                key={sIdx}
                style={{
                  background: 'rgba(15, 23, 42, 0.8)',
                  padding: '10px 14px',
                  borderRadius: 'var(--radius-sm)',
                  border: '1px solid var(--border-subtle)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  fontSize: '0.82rem',
                }}
              >
                <span style={{ color: 'var(--text-muted)' }}>{spec.label}</span>
                <span style={{ fontWeight: 600, color: 'var(--accent-cyan)' }}>{spec.value}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
