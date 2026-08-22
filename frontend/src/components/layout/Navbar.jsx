import React from 'react';
import { 
  MessageSquare, 
  FileText, 
  BarChart2, 
  Zap, 
  Cpu, 
  RefreshCw, 
  Trash2,
  Database,
  Layers
} from 'lucide-react';

export default function Navbar({ 
  activeTab, 
  setActiveTab, 
  serverHealth, 
  docSummary, 
  cacheStats, 
  onResetAll,
  isResetting 
}) {
  const hitRatioPercent = cacheStats?.hit_ratio ? (cacheStats.hit_ratio * 100).toFixed(1) : '0.0';

  const tabs = [
    { id: 'chat', label: 'Chat Studio', icon: MessageSquare, badge: null },
    { id: 'documents', label: 'Document Hub', icon: FileText, badge: docSummary?.total_documents ? `${docSummary.total_documents} docs` : '0' },
    { id: 'evaluation', label: 'Evaluation & IR', icon: BarChart2, badge: '7 Models' },
    { id: 'cache', label: 'Semantic Cache', icon: Zap, badge: `${hitRatioPercent}% hit` },
    { id: 'architecture', label: 'Architecture Flow', icon: Cpu, badge: '2-Stage' },
  ];

  return (
    <header className="navbar-container" style={{
      borderBottom: '1px solid var(--border-subtle)',
      background: 'rgba(9, 13, 22, 0.85)',
      backdropFilter: 'blur(20px)',
      position: 'sticky',
      top: 0,
      zIndex: 50,
      padding: '0 24px',
    }}>
      <div style={{
        maxWidth: '1440px',
        margin: '0 auto',
        height: '70px',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: '16px',
      }}>
        {/* Brand Logo & Title */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
          <div style={{
            width: '38px',
            height: '38px',
            borderRadius: '10px',
            background: 'linear-gradient(135deg, #6366f1 0%, #06b6d4 100%)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: '0 0 16px rgba(99, 102, 241, 0.5)',
            color: '#fff',
          }}>
            <Layers size={22} strokeWidth={2.2} />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span style={{ 
                fontFamily: 'var(--font-display)', 
                fontWeight: 800, 
                fontSize: '1.15rem', 
                letterSpacing: '-0.02em',
                background: 'linear-gradient(90deg, #ffffff 0%, #cbd5e1 100%)',
                WebkitBackgroundClip: 'text',
                WebkitTextFillColor: 'transparent',
              }}>
                RAG Knowledge Assistant
              </span>
              <span className="badge badge-indigo" style={{ fontSize: '0.65rem', padding: '1px 6px' }}>
                PROD v1.0
              </span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '5px' }}>
                <span className={`status-beacon ${serverHealth ? 'online' : 'offline'}`} />
                {serverHealth ? 'API Connected' : 'API Offline'}
              </span>
              <span>•</span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                <Database size={12} style={{ color: 'var(--accent-cyan)' }} />
                <span style={{ color: 'var(--text-secondary)' }}>{docSummary?.total_vectors || 0}</span> vectors
              </span>
            </div>
          </div>
        </div>

        {/* Tab Navigation */}
        <nav style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '8px 14px',
                  borderRadius: 'var(--radius-md)',
                  background: isActive ? 'rgba(99, 102, 241, 0.16)' : 'transparent',
                  color: isActive ? '#ffffff' : 'var(--text-secondary)',
                  border: isActive ? '1px solid rgba(99, 102, 241, 0.4)' : '1px solid transparent',
                  cursor: 'pointer',
                  fontWeight: isActive ? 600 : 500,
                  fontSize: '0.85rem',
                  transition: 'all 0.2s ease',
                  position: 'relative',
                }}
                onMouseEnter={(e) => {
                  if (!isActive) e.currentTarget.style.background = 'rgba(255, 255, 255, 0.04)';
                }}
                onMouseLeave={(e) => {
                  if (!isActive) e.currentTarget.style.background = 'transparent';
                }}
              >
                <Icon size={16} style={{ color: isActive ? 'var(--accent-cyan)' : 'inherit' }} />
                <span>{tab.label}</span>
                {tab.badge && (
                  <span style={{
                    fontSize: '0.65rem',
                    padding: '2px 6px',
                    borderRadius: 'var(--radius-full)',
                    background: isActive ? 'rgba(6, 182, 212, 0.2)' : 'rgba(255, 255, 255, 0.06)',
                    color: isActive ? 'var(--accent-cyan)' : 'var(--text-muted)',
                    fontWeight: 600,
                  }}>
                    {tab.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Quick Actions */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <button
            onClick={onResetAll}
            disabled={isResetting}
            className="btn btn-secondary btn-sm"
            title="Reset FAISS vector index, BM25 index, and Semantic Cache"
            style={{ color: 'var(--accent-rose)', borderColor: 'rgba(244, 63, 94, 0.2)' }}
          >
            <Trash2 size={13} />
            <span>{isResetting ? 'Resetting...' : 'Reset Index'}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
