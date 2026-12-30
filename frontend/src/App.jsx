import React, { useState, useEffect, useRef } from 'react'
import {
  Activity,
  Brain,
  Check,
  Cpu,
  Eye,
  FileText,
  Flame,
  Layers,
  ShieldCheck,
  Sliders,
  Sparkles,
  Stethoscope,
  Upload,
  X,
  Zap,
} from 'lucide-react'
import './App.css'

export default function App() {
  // System Health
  const [health, setHealth] = useState({
    status: 'checking',
    model_loaded: false,
    model_name: 'DenseNet121',
    groq_configured: false,
    groq_model: '',
    gradcam_supported: true,
  })

  // File & Viewport State
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [isInverted, setIsInverted] = useState(false)
  const [isContrast, setIsContrast] = useState(false)
  const [viewMode, setViewMode] = useState('heatmap') // 'original' | 'heatmap' | 'side-by-side'

  // Prediction State
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [isRegenerating, setIsRegenerating] = useState(false)
  const [prediction, setPrediction] = useState(null)
  const [errorMessage, setErrorMessage] = useState(null)

  const fileInputRef = useRef(null)
  const resultsRef = useRef(null)

  // Fetch API Health
  const checkHealth = async () => {
    try {
      const res = await fetch('/health')
      if (res.ok) {
        const data = await res.json()
        setHealth({
          ...data,
          model_name: data.model_name || 'DenseNet121',
        })
      } else {
        setHealth((prev) => ({ ...prev, status: 'offline', model_loaded: false }))
      }
    } catch {
      setHealth((prev) => ({ ...prev, status: 'offline', model_loaded: false }))
    }
  }

  useEffect(() => {
    checkHealth()
    const timer = setInterval(checkHealth, 30000)
    return () => clearInterval(timer)
  }, [])

  // File Handling
  const handleSelectFile = (selected) => {
    if (!selected) return
    const valid = ['image/jpeg', 'image/png', 'image/jpg']
    if (!valid.includes(selected.type) && !selected.name.match(/\.(jpg|jpeg|png)$/i)) {
      setErrorMessage('Please select a valid brain MRI scan image (JPEG or PNG).')
      return
    }
    setFile(selected)
    setPreviewUrl(URL.createObjectURL(selected))
    setPrediction(null)
    setErrorMessage(null)
    setViewMode('heatmap')
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setIsDragging(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSelectFile(e.dataTransfer.files[0])
    }
  }

  const handleClearImage = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(null)
    setPreviewUrl(null)
    setPrediction(null)
    setErrorMessage(null)
    setViewMode('heatmap')
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  // Execute Analysis
  const handleAnalyze = async () => {
    if (!file) return

    setIsAnalyzing(true)
    setErrorMessage(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch('/predict?include_heatmap=true&include_summary=true', {
        method: 'POST',
        body: formData,
      })

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}))
        throw new Error(errJson.detail || `HTTP Error ${res.status}`)
      }

      const data = await res.json()
      setPrediction(data)
      setViewMode(data.heatmap_overlay ? 'heatmap' : 'original')

      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: 'smooth' })
      }, 150)
    } catch (err) {
      setErrorMessage(err.message || 'Analysis could not be completed.')
    } finally {
      setIsAnalyzing(false)
    }
  }

  // Regenerate Groq AI Report
  const handleRegenerate = async () => {
    if (!prediction) return
    setIsRegenerating(true)

    try {
      const res = await fetch('/summarize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          predicted_class: prediction.predicted_class,
          confidence: prediction.confidence,
          probabilities: prediction.probabilities,
        }),
      })

      if (!res.ok) throw new Error('Could not regenerate report')
      const newSummary = await res.json()
      setPrediction((prev) => ({ ...prev, summary: newSummary }))
    } catch (err) {
      setErrorMessage(err.message)
    } finally {
      setIsRegenerating(false)
    }
  }

  const getSeverityBadge = (cls) => {
    const c = (cls || '').toLowerCase()
    if (c === 'glioma') {
      return {
        text: 'High Attention Required · Infiltrative Neoplasm',
        className: 'badge-glioma',
      }
    }
    if (c === 'pituitary') {
      return {
        text: 'Neurosurgical Consultation · Sellar/Parasellar Mass',
        className: 'badge-pituitary',
      }
    }
    return {
      text: 'Unremarkable Scan · No Neoplasm Detected',
      className: 'badge-notumor',
    }
  }

  return (
    <div className="dignostx-workspace">
      {/* 1. Global Navigation Bar */}
      <nav className="global-nav">
        <div className="global-nav-container">
          <a href="#" className="global-nav-brand">
            <div className="brand-icon-halo">
              <Brain size={18} className="brand-icon" />
            </div>
            <div className="brand-text-stack">
              <span className="brand-title">Brain MRI Analyzer</span>
              <span className="brand-tag">NeuroAI Workstation</span>
            </div>
          </a>

          <div className="global-nav-links">
            <a href="#overview" className="global-nav-link">MRI Viewport</a>
            <a href="#diagnostics" className="global-nav-link">Diagnostic Suite</a>
            <a href="#architecture" className="global-nav-link">Project Overview</a>
            <a href="/docs" target="_blank" rel="noreferrer" className="global-nav-link">API Docs</a>
          </div>

          <div className="nav-badges-cluster">
            <div className="system-status-indicator active-pill">
              <span className={`status-dot ${health.model_loaded ? 'pulse-green' : 'offline'}`} />
              <span className="status-label">
                {health.model_name || 'DenseNet121'} {health.model_loaded ? 'Active' : 'Offline'}
              </span>
            </div>
          </div>
        </div>
      </nav>

      {/* 2. Frosted Sub-Navigation Banner */}
      <header className="sub-nav-frosted">
        <div className="sub-nav-container">
          <div className="sub-nav-title-group">
            <h2 className="sub-nav-title">Brain MRI Analysis</h2>
            <span className="sub-nav-subtitle">DenseNet121 Neural Vision & Explainable AI (Grad-CAM)</span>
          </div>

          <div className="sub-nav-actions">
            <div className="system-status-indicator groq-pill">
              <Sparkles size={14} className="groq-icon" />
              <span>
                Groq AI: {health.groq_configured ? health.groq_model || 'Active' : 'Fallback Engine'}
              </span>
            </div>

            <button
              id="subnav-btn-analyze"
              className="btn-primary-glow"
              onClick={handleAnalyze}
              disabled={!file || isAnalyzing}
            >
              <Zap size={14} />
              <span>{isAnalyzing ? 'Analyzing Scan…' : 'Analyze MRI Scan'}</span>
            </button>
          </div>
        </div>
      </header>

      {/* 3. Hero & Medical PACS Viewport */}
      <section id="overview" className="tile-hero">
        <div className="ambient-glow-circle glow-top" />
        <div className="ambient-glow-circle glow-right" />

        <div className="tile-hero-inner">
          <div className="hero-kicker-pill">
            <Activity size={13} />
            <span>NEURO-ONCOLOGY DECISION SUPPORT</span>
          </div>

          <h1 className="hero-display hero-title">
            Precision Brain MRI Diagnostics.
          </h1>
          <p className="lead-text hero-lead">
            Automated multi-class brain tumor classification with real-time Explainable AI
            Grad-CAM heatmap localization and Groq LLM clinical reasoning.
          </p>

          <div className="hero-ctas">
            <button
              id="btn-choose-file"
              className="btn-primary-glow"
              onClick={() => fileInputRef.current?.click()}
            >
              <Upload size={17} />
              <span>{file ? 'Change MRI Scan' : 'Select Brain MRI Scan'}</span>
            </button>

            {file && (
              <button
                id="btn-hero-analyze"
                className="btn-secondary-glow"
                onClick={handleAnalyze}
                disabled={isAnalyzing}
              >
                <Zap size={16} />
                <span>{isAnalyzing ? 'Processing DenseNet121 & Heatmap…' : 'Run Full Evaluation'}</span>
              </button>
            )}

            <input
              id="apple-file-input"
              ref={fileInputRef}
              type="file"
              accept="image/png, image/jpeg, image/jpg"
              style={{ display: 'none' }}
              onChange={(e) => e.target.files?.[0] && handleSelectFile(e.target.files[0])}
            />
          </div>

          {/* View Mode Segmented Controls */}
          {prediction?.heatmap_overlay && (
            <div className="segmented-control-bar">
              <button
                className={`segmented-btn ${viewMode === 'original' ? 'active' : ''}`}
                onClick={() => setViewMode('original')}
              >
                Original MRI
              </button>
              <button
                className={`segmented-btn ${viewMode === 'heatmap' ? 'active' : ''}`}
                onClick={() => setViewMode('heatmap')}
              >
                Grad-CAM Heatmap
              </button>
              <button
                className={`segmented-btn ${viewMode === 'side-by-side' ? 'active' : ''}`}
                onClick={() => setViewMode('side-by-side')}
              >
                Side-by-Side
              </button>
            </div>
          )}

          {/* Medical PACS Viewport */}
          <div className="product-pedestal">
            {previewUrl ? (
              viewMode === 'side-by-side' && prediction?.heatmap_overlay ? (
                /* Side-by-side Comparison */
                <div className="side-by-side-frame">
                  <div className="side-card">
                    <span className="side-card-label">Original MRI</span>
                    <div className="hud-corner top-left" />
                    <div className="hud-corner top-right" />
                    <div className="hud-corner bottom-left" />
                    <div className="hud-corner bottom-right" />
                    <img
                      src={previewUrl}
                      alt="Original Brain MRI Scan"
                      className={`xray-image-render ${isInverted ? 'inverted' : ''} ${
                        isContrast ? 'contrast' : ''
                      }`}
                    />
                  </div>
                  <div className="side-card">
                    <span className="side-card-label">Grad-CAM Heatmap Overlay</span>
                    <div className="hud-corner top-left" />
                    <div className="hud-corner top-right" />
                    <div className="hud-corner bottom-left" />
                    <div className="hud-corner bottom-right" />
                    <img
                      src={prediction.heatmap_overlay}
                      alt="Grad-CAM Heatmap Overlay"
                      className="xray-image-render"
                    />
                  </div>
                </div>
              ) : (
                /* Single PACS Display */
                <div className="xray-product-frame">
                  {/* HUD Corner Reticles */}
                  <div className="hud-corner top-left" />
                  <div className="hud-corner top-right" />
                  <div className="hud-corner bottom-left" />
                  <div className="hud-corner bottom-right" />

                  {/* Telemetry Bar */}
                  <div className="pacs-telemetry-overlay">
                    <span className="telemetry-badge">SEQ: AXIAL T2 / FLAIR</span>
                    <span className="telemetry-badge">RES: 224×224 · RGB</span>
                    <span className="telemetry-badge">MODEL: DENSENET121</span>
                  </div>

                  <img
                    src={
                      viewMode === 'heatmap' && prediction?.heatmap_overlay
                        ? prediction.heatmap_overlay
                        : previewUrl
                    }
                    alt="Brain MRI subject"
                    className={`xray-image-render ${
                      viewMode === 'original' && isInverted ? 'inverted' : ''
                    } ${viewMode === 'original' && isContrast ? 'contrast' : ''}`}
                  />

                  {/* In-image Controls */}
                  <div className="xray-controls-overlay">
                    {viewMode === 'original' && (
                      <>
                        <button
                          id="btn-apple-invert"
                          className={`btn-control-chip ${isInverted ? 'active' : ''}`}
                          onClick={() => setIsInverted(!isInverted)}
                          title="Invert Grayscale Polarity"
                        >
                          <Eye size={18} />
                        </button>

                        <button
                          id="btn-apple-contrast"
                          className={`btn-control-chip ${isContrast ? 'active' : ''}`}
                          onClick={() => setIsContrast(!isContrast)}
                          title="Enhance Soft Tissue Contrast"
                        >
                          <Sliders size={18} />
                        </button>
                      </>
                    )}

                    <button
                      id="btn-apple-clear"
                      className="btn-control-chip"
                      onClick={handleClearImage}
                      title="Remove Current Scan"
                    >
                      <X size={18} />
                    </button>
                  </div>
                </div>
              )
            ) : (
              /* Dropzone Placeholder */
              <div className="xray-product-frame empty-frame">
                <div className="hud-corner top-left" />
                <div className="hud-corner top-right" />
                <div className="hud-corner bottom-left" />
                <div className="hud-corner bottom-right" />

                <div
                  id="apple-dropzone"
                  className={`dropzone-empty-pedestal ${isDragging ? 'dragover' : ''}`}
                  onDragOver={(e) => {
                    e.preventDefault()
                    setIsDragging(true)
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <div className="dropzone-icon-halo">
                    <Upload size={30} className="dropzone-icon" />
                  </div>
                  <p className="body-strong" style={{ color: '#f8fafc', marginTop: '14px' }}>
                    Drop brain MRI scan here, or click to browse
                  </p>
                  <p className="caption-text" style={{ color: '#94a3b8', marginTop: '6px' }}>
                    Supports high-resolution Axial, Coronal, and Sagittal JPEG & PNG images
                  </p>
                </div>
              </div>
            )}

            {file && (
              <div className="file-info-pill">
                <span className="file-name">{file.name}</span>
                <span className="file-meta">· {(file.size / 1024).toFixed(0)} KB · DenseNet121 Preprocessed (224×224)</span>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* 4. Diagnostics & Explainable AI Suite */}
      <section id="diagnostics" ref={resultsRef} className="tile-dark">
        <div className="tile-dark-inner">
          <div className="dark-tile-header">
            <div className="dark-tile-kicker">
              <Activity size={14} />
              <span>Pathological Classification & Visual Localization</span>
            </div>
            <h2 className="display-lg dark-tile-headline">
              Neural Explainability. Clinical Certainty.
            </h2>
          </div>

          {!prediction ? (
            <div className="empty-results-box">
              <Brain size={44} style={{ color: '#38bdf8', opacity: 0.6, marginBottom: '16px' }} />
              <p className="body-text" style={{ color: '#94a3b8' }}>
                Upload a brain MRI scan above and select &ldquo;Analyze MRI Scan&rdquo; to execute
                DenseNet121 classification, project the Grad-CAM activation heatmap, and generate
                Groq AI clinical reasoning.
              </p>
            </div>
          ) : (
            <>
              {/* Grand Diagnostic Verdict Card */}
              <div className="verdict-spotlight-card">
                <div className="verdict-top-row">
                  <span className="verdict-kicker">PRIMARY AI CLASSIFICATION</span>
                  <span className={`verdict-badge ${getSeverityBadge(prediction.predicted_class).className}`}>
                    {getSeverityBadge(prediction.predicted_class).text}
                  </span>
                </div>

                <div className="verdict-class-name">
                  {prediction.predicted_class.toUpperCase()}
                </div>

                <div className="verdict-metrics-row">
                  <div className="metric-chip">
                    <span className="metric-label">Confidence Score</span>
                    <span className="metric-value">{(prediction.confidence * 100).toFixed(1)}%</span>
                  </div>
                  <div className="metric-divider" />
                  <div className="metric-chip">
                    <span className="metric-label">Inference Latency</span>
                    <span className="metric-value">{prediction.inference_time_ms} ms</span>
                  </div>
                  <div className="metric-divider" />
                  <div className="metric-chip">
                    <span className="metric-label">Model Architecture</span>
                    <span className="metric-value">{health.model_name || 'DenseNet121'}</span>
                  </div>
                </div>
              </div>

              {/* 3-Column Differential Grid */}
              <div className="differential-grid">
                {prediction.breakdown.map((item) => {
                  const isTop = item.class_name.toLowerCase() === prediction.predicted_class.toLowerCase()
                  return (
                    <div
                      key={item.class_name}
                      className={`differential-card ${isTop ? 'highlight' : ''}`}
                    >
                      <div className="diff-card-header">
                        <span className="diff-card-label">{item.class_name.toUpperCase()}</span>
                        {isTop && <span className="diff-card-tag">Identified</span>}
                      </div>
                      <div className="diff-card-percentage">{item.percentage}</div>
                      <div className="diff-card-bar-track">
                        <div
                          className="diff-card-bar-fill"
                          style={{ width: `${item.probability * 100}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>

              {/* Explainable AI (Grad-CAM) Visual Evidence Card */}
              {prediction.heatmap_overlay && (
                <div className="xai-card">
                  <div className="xai-header">
                    <div className="xai-title-group">
                      <Flame size={20} className="flame-icon" />
                      <span className="sheet-section-title">Explainable AI (Grad-CAM) Visual Evidence</span>
                    </div>
                    <span className="xai-tag">Target Layer: relu</span>
                  </div>

                  <p className="sheet-section-body">
                    Gradient-weighted Class Activation Mapping (Grad-CAM) backpropagates class gradients
                    into DenseNet121&apos;s final convolutional feature maps (<strong>relu</strong> layer).
                    The colored overlay pinpoints the anatomical brain regions (such as hyperintense mass margins,
                    peritumoral edema, and mass effect) that most heavily dictated the model&apos;s decision.
                  </p>

                  <div className="heatmap-legend-bar">
                    <div className="heatmap-gradient-track" />
                    <div className="heatmap-legend-labels">
                      <span>Low Activation (Normal Baseline Tissue)</span>
                      <span>Moderate Focus</span>
                      <span>High Pathological Focus (Tumor Core)</span>
                    </div>
                  </div>
                </div>
              )}

              {/* Groq AI Clinical Report */}
              {prediction.summary && (
                <div className="groq-editorial-sheet">
                  <div className="report-header-badge">
                    <Sparkles size={16} />
                    <span>Groq LLM Clinical Reasoning & Differential Synthesis</span>
                  </div>

                  {/* Overview */}
                  <div className="sheet-section">
                    <span className="sheet-section-title">Clinical Overview</span>
                    <h3 className="sheet-section-headline">
                      {prediction.summary.overview}
                    </h3>
                  </div>

                  {/* Findings */}
                  <div className="sheet-section">
                    <span className="sheet-section-title">Radiological & Pathological Context</span>
                    <p className="sheet-section-body">
                      {prediction.summary.findings_interpretation}
                    </p>
                  </div>

                  {/* Recommended Actions */}
                  {prediction.summary.recommended_actions?.length > 0 && (
                    <div className="sheet-section">
                      <span className="sheet-section-title">Actionable Next Steps</span>
                      <ul className="recommendations-apple-list">
                        {prediction.summary.recommended_actions.map((act, idx) => (
                          <li key={idx}>
                            <Check size={16} className="check-icon" />
                            <span>{act}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Differential Considerations */}
                  {prediction.summary.differential_notes && (
                    <div className="sheet-section">
                      <span className="sheet-section-title">Differential Considerations</span>
                      <p className="sheet-section-body muted-body">
                        {prediction.summary.differential_notes}
                      </p>
                    </div>
                  )}

                  {/* Controls & Notice */}
                  <div className="report-controls-row">
                    <span className="fine-print" style={{ color: '#94a3b8' }}>
                      Report engine: {prediction.summary.source === 'groq_ai' ? 'Groq Llama-3.3 Neuro-Radiology Synthesis' : 'Rule-Based Fallback Engine'}
                    </span>

                    <button
                      id="btn-apple-regenerate"
                      className="btn-secondary-pill-on-dark"
                      onClick={handleRegenerate}
                      disabled={isRegenerating}
                    >
                      <Sparkles size={14} />
                      <span>{isRegenerating ? 'Synthesizing…' : 'Regenerate Clinical Summary'}</span>
                    </button>
                  </div>

                  <p className="fine-print disclaimer-text">
                    {prediction.summary.disclaimer}
                  </p>
                </div>
              )}
            </>
          )}
        </div>
      </section>

      {/* 5. Project Overview & System Architecture */}
      <section id="architecture" className="tile-architecture">
        <div className="tile-parchment-inner">
          <div className="section-pill-tag">
            <ShieldCheck size={14} />
            <span>NEURO-DIAGNOSTIC SYSTEM ARCHITECTURE</span>
          </div>

          <h2 className="display-lg" style={{ color: '#f8fafc', marginTop: '12px' }}>
            Brain MRI Analyzer Platform Overview.
          </h2>

          <p className="body-text architecture-lead">
            Brain MRI Analyzer is an AI-powered neuro-imaging decision support system designed to assist
            radiologists, neuro-oncologists, and clinical researchers in the preliminary analysis
            and classification of brain MRI scans. The system automatically categorizes images into
            three distinct pathological conditions: <strong>GLIOMA</strong>, <strong>NO TUMOR</strong>,
            and <strong>PITUITARY TUMOR</strong>. To bridge the gap between deep learning and clinical trust,
            the system integrates Explainable AI (XAI) using Grad-CAM heatmaps to visually validate
            findings and synthesizes structured second opinions with Groq LLM clinical reasoning.
          </p>

          <div className="utility-grid">
            <div className="store-utility-card">
              <div className="card-icon-box cyan-glow">
                <Brain size={22} />
              </div>
              <h3 className="card-title-apple">DenseNet121 Vision Backbone</h3>
              <p className="body-text" style={{ color: '#94a3b8' }}>
                121-layer Densely Connected Convolutional Network with extensive feature reuse.
                Each layer receives collective knowledge from all preceding layers, maximizing
                gradient flow and capturing subtle tumor boundaries without vanishing gradients.
              </p>
              <div className="card-footer-pill">
                <span>Input: 224×224 RGB · Softmax Output</span>
              </div>
            </div>

            <div className="store-utility-card">
              <div className="card-icon-box purple-glow">
                <Flame size={22} />
              </div>
              <h3 className="card-title-apple">Explainable AI (Grad-CAM)</h3>
              <p className="body-text" style={{ color: '#94a3b8' }}>
                Gradient-weighted Class Activation Mapping computes gradients of the target class score
                with respect to the final convolutional activation layer (<code>relu</code>), projecting
                intuitive visual heatmaps directly over the original MRI scan.
              </p>
              <div className="card-footer-pill">
                <span>2D JET Colormap · Real-time Blending</span>
              </div>
            </div>

            <div className="store-utility-card">
              <div className="card-icon-box blue-glow">
                <Cpu size={22} />
              </div>
              <h3 className="card-title-apple">FastAPI & Groq Synthesis</h3>
              <p className="body-text" style={{ color: '#94a3b8' }}>
                High-throughput asynchronous REST API providing sub-second image validation,
                real-time inference, and instant structured radiological reports including clinical
                findings, differential notes, and recommended diagnostic steps.
              </p>
              <div className="card-footer-pill">
                <span>Python · Uvicorn · REST API</span>
              </div>
            </div>
          </div>

          <div className="clinical-purpose-box">
            <p className="caption-text" style={{ color: '#94a3b8', lineHeight: 1.6 }}>
              <strong>Clinical Intended Use:</strong> Brain MRI Analyzer is designed solely as a clinical decision-support
              and second-opinion tool. It is not intended to replace certified neuroradiologists, neurological examinations,
              or histopathological biopsy confirmation. The system is currently specialized in differentiating between
              Glioma, No Tumor, and Pituitary tumor brain MRI scans.
            </p>
          </div>

          {errorMessage && (
            <div className="error-banner">
              <p className="body-text" style={{ color: '#f43f5e' }}>{errorMessage}</p>
            </div>
          )}
        </div>
      </section>

      {/* 6. Medical Workstation Footer */}
      <footer className="apple-footer">
        <div className="footer-container">
          <div className="footer-legal-callout">
            1. Brain MRI Analyzer is an AI-powered neuro-imaging decision-support platform. All model predictions,
            Grad-CAM heatmap overlays, and AI clinical summaries are intended solely for preliminary assistance
            and must be verified by a board-certified radiologist or licensed medical professional.
            <br />
            2. System scope is specifically calibrated for Glioma, Pituitary, and No Tumor brain MRI analysis.
          </div>

          <div className="footer-base-row">
            <div>Copyright © 2026 Brain MRI Analyzer NeuroAI. All rights reserved.</div>
            <div style={{ display: 'flex', gap: '20px' }}>
              <a href="/docs" target="_blank" rel="noreferrer" className="footer-link">API Documentation</a>
              <a href="/health" target="_blank" rel="noreferrer" className="footer-link">System Health</a>
            </div>
          </div>
        </div>
      </footer>
    </div>
  )
}
