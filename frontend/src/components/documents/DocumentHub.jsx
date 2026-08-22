import React, { useState, useRef } from 'react';
import { 
  UploadCloud, 
  FileText, 
  Trash2, 
  Layers, 
  Database, 
  CheckCircle2, 
  AlertCircle, 
  RefreshCw,
  Sparkles,
  Sliders,
  FileCheck
} from 'lucide-react';
import { api } from '../../api/client';

export default function DocumentHub({ docSummary, onRefreshSummary, isRefreshing }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [strategy, setStrategy] = useState('word');
  const [chunkSize, setChunkSize] = useState(300);
  const [overlap, setOverlap] = useState(50);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState(null);
  const [deletingFile, setDeletingFile] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      setSelectedFile(file);
      setUploadStatus(null);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file) {
      const ext = file.name.split('.').pop().toLowerCase();
      if (['pdf', 'txt', 'text', 'md', 'markdown'].includes(ext)) {
        setSelectedFile(file);
        setUploadStatus(null);
      } else {
        setUploadStatus({
          type: 'error',
          message: 'Unsupported file type. Please upload a .pdf, .txt, or .md file.',
        });
      }
    }
  };

  const handleUpload = async () => {
    if (!selectedFile || isUploading) return;
    setIsUploading(true);
    setUploadStatus(null);

    try {
      const response = await api.documents.upload(selectedFile, {
        strategy,
        chunkSize,
        overlap,
      });

      setUploadStatus({
        type: 'success',
        message: response.message,
        data: response.data,
      });
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
      onRefreshSummary();
    } catch (err) {
      setUploadStatus({
        type: 'error',
        message: err.message,
      });
    } finally {
      setIsUploading(false);
    }
  };

  const handleDelete = async (filename) => {
    if (deletingFile) return;
    setDeletingFile(filename);
    try {
      await api.documents.delete(filename);
      onRefreshSummary();
    } catch (err) {
      alert(`Failed to delete document: ${err.message}`);
    } finally {
      setDeletingFile(null);
    }
  };

  return (
    <div style={{
      maxWidth: '1440px',
      margin: '0 auto',
      padding: '24px',
      display: 'flex',
      flexDirection: 'column',
      gap: '24px',
    }}>
      {/* Overview Statistics Top Banner */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
        gap: '16px',
      }}>
        <div className="stat-card">
          <span className="label">Indexed Documents</span>
          <span className="value" style={{ color: 'var(--accent-primary)' }}>
            {docSummary?.total_documents || 0}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Active PDF, TXT, MD files
          </span>
        </div>

        <div className="stat-card">
          <span className="label">FAISS Vector Embeddings</span>
          <span className="value" style={{ color: 'var(--accent-cyan)' }}>
            {docSummary?.total_vectors || 0}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            384-d normalized Cosine vectors
          </span>
        </div>

        <div className="stat-card">
          <span className="label">BM25 Sparse Documents</span>
          <span className="value" style={{ color: 'var(--accent-emerald)' }}>
            {docSummary?.total_sparse_docs || 0}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Inverted keyword postings indexed
          </span>
        </div>

        <div className="stat-card">
          <span className="label">Embedding Model</span>
          <span className="value" style={{ fontSize: '1.15rem', color: 'var(--accent-amber)' }}>
            all-MiniLM-L6-v2
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Fast local CPU/GPU embedding
          </span>
        </div>
      </div>

      {/* Upload Zone & Chunking Configuration */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: '1.2fr 1fr',
        gap: '24px',
      }}>
        {/* Dropzone Container */}
        <div 
          className="glass-panel"
          onDragOver={(e) => e.preventDefault()}
          onDrop={handleDrop}
          style={{
            padding: '30px',
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            textAlign: 'center',
            border: '2px dashed var(--border-medium)',
            borderRadius: 'var(--radius-lg)',
            cursor: 'pointer',
            position: 'relative',
            background: selectedFile ? 'rgba(99, 102, 241, 0.04)' : 'var(--bg-card)',
            transition: 'all 0.2s ease',
          }}
          onClick={() => fileInputRef.current?.click()}
        >
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileChange}
            accept=".pdf,.txt,.text,.md,.markdown"
            style={{ display: 'none' }}
          />

          <div style={{
            width: '60px',
            height: '60px',
            borderRadius: '50%',
            background: 'rgba(99, 102, 241, 0.15)',
            color: 'var(--accent-primary)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            marginBottom: '16px',
          }}>
            <UploadCloud size={30} />
          </div>

          <h3 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '6px' }}>
            {selectedFile ? selectedFile.name : 'Choose a file or drag & drop'}
          </h3>
          <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', maxWidth: '380px', marginBottom: '16px' }}>
            {selectedFile 
              ? `${(selectedFile.size / 1024).toFixed(1)} KB — Ready to ingest`
              : 'Supports Adobe PDF (.pdf), Markdown (.md), and Plain Text (.txt)'}
          </p>

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={(e) => {
              e.stopPropagation();
              fileInputRef.current?.click();
            }}
          >
            Browse Local File
          </button>
        </div>

        {/* Chunking Settings & Upload Trigger */}
        <div className="glass-panel" style={{ padding: '24px', display: 'flex', flexDirection: 'column', gap: '18px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '12px' }}>
            <Sliders size={18} style={{ color: 'var(--accent-cyan)' }} />
            <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>Ingestion Chunking Strategy</h3>
          </div>

          {/* Strategy Selection */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            <label style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
              Chunking Unit Strategy
            </label>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '6px' }}>
              {['word', 'character', 'sentence', 'paragraph'].map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setStrategy(s)}
                  style={{
                    padding: '8px 4px',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.75rem',
                    fontWeight: strategy === s ? 700 : 500,
                    background: strategy === s ? 'var(--accent-primary)' : 'rgba(255, 255, 255, 0.05)',
                    color: strategy === s ? '#ffffff' : 'var(--text-secondary)',
                    border: strategy === s ? '1px solid var(--accent-primary)' : '1px solid var(--border-subtle)',
                    cursor: 'pointer',
                    textTransform: 'capitalize',
                  }}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          {/* Chunk Size Slider */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem' }}>
              <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Chunk Size Metric</span>
              <span style={{ fontWeight: 700, color: 'var(--accent-cyan)' }}>{chunkSize} {strategy}s</span>
            </div>
            <input
              type="range"
              min={strategy === 'paragraph' ? 1 : strategy === 'sentence' ? 2 : 50}
              max={strategy === 'paragraph' ? 10 : strategy === 'sentence' ? 20 : 1000}
              step={strategy === 'paragraph' || strategy === 'sentence' ? 1 : 25}
              value={chunkSize}
              onChange={(e) => setChunkSize(parseInt(e.target.value))}
            />
          </div>

          {/* Overlap Slider */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem' }}>
              <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>Sliding Window Overlap</span>
              <span style={{ fontWeight: 700, color: 'var(--accent-amber)' }}>{overlap} {strategy}s</span>
            </div>
            <input
              type="range"
              min={0}
              max={Math.floor(chunkSize * 0.5)}
              step={strategy === 'paragraph' || strategy === 'sentence' ? 1 : 5}
              value={overlap}
              onChange={(e) => setOverlap(parseInt(e.target.value))}
            />
          </div>

          {/* Upload Button */}
          <button
            onClick={handleUpload}
            disabled={!selectedFile || isUploading}
            className="btn btn-primary btn-lg"
            style={{ width: '100%', marginTop: 'auto' }}
          >
            {isUploading ? (
              <>
                <RefreshCw size={18} className="spin-slow" />
                <span>Parsing, Embedding & Indexing...</span>
              </>
            ) : (
              <>
                <FileCheck size={18} />
                <span>Ingest Document & Build Indexes</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Upload Feedback Status Banner */}
      {uploadStatus && (
        <div style={{
          padding: '14px 18px',
          borderRadius: 'var(--radius-md)',
          background: uploadStatus.type === 'success' ? 'rgba(16, 185, 129, 0.12)' : 'rgba(244, 63, 94, 0.12)',
          border: uploadStatus.type === 'success' ? '1px solid rgba(16, 185, 129, 0.3)' : '1px solid rgba(244, 63, 94, 0.3)',
          color: uploadStatus.type === 'success' ? '#6ee7b7' : '#fda4af',
          display: 'flex',
          alignItems: 'center',
          gap: '12px',
          fontSize: '0.88rem',
        }} className="animate-fade-in">
          {uploadStatus.type === 'success' ? <CheckCircle2 size={20} /> : <AlertCircle size={20} />}
          <div style={{ flex: 1 }}>
            <div>{uploadStatus.message}</div>
            {uploadStatus.data && (
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '4px' }}>
                Generated <strong>{uploadStatus.data.chunks_generated}</strong> chunks across <strong>{uploadStatus.data.pages_parsed}</strong> page(s) with <strong>{uploadStatus.data.strategy}</strong> strategy.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Document Library Table */}
      <div className="glass-panel" style={{ overflow: 'hidden' }}>
        <div style={{
          padding: '16px 20px',
          borderBottom: '1px solid var(--border-subtle)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <FileText size={18} style={{ color: 'var(--accent-primary)' }} />
            <h3 style={{ fontSize: '1rem', fontWeight: 700 }}>Indexed Document Library</h3>
          </div>
          <button
            onClick={onRefreshSummary}
            disabled={isRefreshing}
            className="btn btn-secondary btn-sm"
          >
            <RefreshCw size={13} className={isRefreshing ? 'spin-slow' : ''} />
            <span>Refresh</span>
          </button>
        </div>

        {(!docSummary?.documents || docSummary.documents.length === 0) ? (
          <div style={{ padding: '40px 20px', textAlign: 'center', color: 'var(--text-muted)' }}>
            <Database size={36} style={{ margin: '0 auto 12px auto', opacity: 0.4 }} />
            <p style={{ fontSize: '0.9rem' }}>No documents have been indexed yet.</p>
            <p style={{ fontSize: '0.75rem', marginTop: '4px' }}>Upload a PDF, TXT, or Markdown document above to begin answering queries.</p>
          </div>
        ) : (
          <table className="custom-table">
            <thead>
              <tr>
                <th>Document Name</th>
                <th>Pages</th>
                <th>Chunks</th>
                <th>Sample Content Snippet</th>
                <th style={{ textAlign: 'right' }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {docSummary.documents.map((doc) => (
                <tr key={doc.filename}>
                  <td style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <FileText size={15} style={{ color: 'var(--accent-cyan)' }} />
                      <span>{doc.filename}</span>
                    </div>
                  </td>
                  <td>
                    <span className="badge badge-muted">
                      {doc.pages_count} {doc.pages_count === 1 ? 'page' : 'pages'}
                    </span>
                  </td>
                  <td>
                    <span className="badge badge-indigo">
                      {doc.chunks_count} chunks
                    </span>
                  </td>
                  <td style={{ maxWidth: '350px', fontSize: '0.8rem', color: 'var(--text-muted)', fontStyle: 'italic' }}>
                    "{doc.sample_text}"
                  </td>
                  <td style={{ textAlign: 'right' }}>
                    <button
                      onClick={() => handleDelete(doc.filename)}
                      disabled={deletingFile === doc.filename}
                      className="btn btn-danger btn-sm"
                      title="Remove document and invalidate cache"
                    >
                      <Trash2 size={13} />
                      <span>{deletingFile === doc.filename ? 'Removing...' : 'Delete'}</span>
                    </button>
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
