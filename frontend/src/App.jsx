import React, { useState, useEffect } from 'react';
import Navbar from './components/layout/Navbar';
import ChatStudio from './components/chat/ChatStudio';
import DocumentHub from './components/documents/DocumentHub';
import EvaluationStudio from './components/evaluation/EvaluationStudio';
import CacheDashboard from './components/cache/CacheDashboard';
import ArchitectureFlow from './components/architecture/ArchitectureFlow';
import { api } from './api/client';

export default function App() {
  const [activeTab, setActiveTab] = useState('chat');
  const [serverHealth, setServerHealth] = useState(false);
  const [docSummary, setDocSummary] = useState(null);
  const [cacheStats, setCacheStats] = useState(null);
  const [isResetting, setIsResetting] = useState(false);
  const [isRefreshingSummary, setIsRefreshingSummary] = useState(false);
  const [isRefreshingCache, setIsRefreshingCache] = useState(false);

  // Poll system health
  const checkHealth = async () => {
    try {
      const res = await api.getHealth();
      setServerHealth(res.status === 'healthy');
    } catch {
      setServerHealth(false);
    }
  };

  // Fetch document summary
  const fetchDocSummary = async () => {
    setIsRefreshingSummary(true);
    try {
      const res = await api.documents.getSummary();
      setDocSummary(res);
    } catch (err) {
      console.error('Failed to load document summary:', err);
    } finally {
      setIsRefreshingSummary(false);
    }
  };

  // Fetch cache stats
  const fetchCacheStats = async () => {
    setIsRefreshingCache(true);
    try {
      const res = await api.cache.getStats();
      setCacheStats(res);
    } catch (err) {
      console.error('Failed to load cache stats:', err);
    } finally {
      setIsRefreshingCache(false);
    }
  };

  useEffect(() => {
    checkHealth();
    fetchDocSummary();
    fetchCacheStats();

    const interval = setInterval(() => {
      checkHealth();
    }, 15000);

    return () => clearInterval(interval);
  }, []);

  const handleResetAll = async () => {
    if (!confirm('Are you sure you want to reset all FAISS vector embeddings, BM25 indices, and Semantic Cache?')) {
      return;
    }
    setIsResetting(true);
    try {
      await api.documents.reset();
      await fetchDocSummary();
      await fetchCacheStats();
      alert('Successfully reset knowledge base and semantic cache.');
    } catch (err) {
      alert(`Reset failed: ${err.message}`);
    } finally {
      setIsResetting(false);
    }
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        serverHealth={serverHealth}
        docSummary={docSummary}
        cacheStats={cacheStats}
        onResetAll={handleResetAll}
        isResetting={isResetting}
      />

      <main style={{ flex: 1 }}>
        {activeTab === 'chat' && (
          <ChatStudio 
            onCacheUpdated={fetchCacheStats} 
          />
        )}

        {activeTab === 'documents' && (
          <DocumentHub
            docSummary={docSummary}
            onRefreshSummary={fetchDocSummary}
            isRefreshing={isRefreshingSummary}
          />
        )}

        {activeTab === 'evaluation' && (
          <EvaluationStudio />
        )}

        {activeTab === 'cache' && (
          <CacheDashboard
            cacheStats={cacheStats}
            onRefreshStats={fetchCacheStats}
            isRefreshing={isRefreshingCache}
          />
        )}

        {activeTab === 'architecture' && (
          <ArchitectureFlow />
        )}
      </main>
    </div>
  );
}
