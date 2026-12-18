import { useEffect, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  FileSpreadsheet,
  RotateCcw,
  Search,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  XCircle,
} from 'lucide-react'

const API_BASE = ''

export default function App() {
  const [health, setHealth] = useState(null)
  const [dataset, setDataset] = useState(null)
  const [customerId, setCustomerId] = useState('')
  const [prediction, setPrediction] = useState(null)
  const [loadingPredict, setLoadingPredict] = useState(false)
  const [loadingUpload, setLoadingUpload] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')
  const [uploadMsg, setUploadMsg] = useState('')
  const [dragging, setDragging] = useState(false)
  const fileInputRef = useRef(null)

  async function fetchHealthAndInitial() {
    try {
      const res = await fetch(`${API_BASE}/api/health`)
      const data = await res.json()
      setHealth(data)
      setDataset(data.active_dataset)

      const firstGood = data.active_dataset?.sample_customer_ids?.good_examples?.[0]
      if (firstGood) {
        setCustomerId(firstGood)
        await screenCustomer(firstGood)
      }
    } catch {
      setErrorMsg('Cannot reach Python FastAPI backend on port 8000. Please start the backend server.')
    }
  }

  useEffect(() => {
    fetchHealthAndInitial()
  }, [])

  async function screenCustomer(targetId) {
    const cleanId = (targetId ?? customerId).trim()
    if (!cleanId) {
      setErrorMsg('Please enter a Customer ID to screen.')
      return
    }
    setErrorMsg('')
    setLoadingPredict(true)
    try {
      const res = await fetch(`${API_BASE}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ customer_id: cleanId }),
      })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Prediction failed.')
      }
      setCustomerId(cleanId)
      setPrediction(data)
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setLoadingPredict(false)
    }
  }

  async function handleFileUpload(file) {
    if (!file) return
    setErrorMsg('')
    setUploadMsg('')
    setLoadingUpload(true)

    try {
      const formData = new FormData()
      formData.append('file', file)
      const res = await fetch(`${API_BASE}/api/upload-dataset`, {
        method: 'POST',
        body: formData,
      })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Upload failed.')
      }
      setDataset(data.dataset)
      setUploadMsg(data.message)

      const firstUploadedId =
        data.dataset?.preview_rows?.[0]?.customer_id ||
        data.dataset?.sample_customer_ids?.bad_examples?.[0] ||
        data.dataset?.sample_customer_ids?.good_examples?.[0]

      if (firstUploadedId) {
        await screenCustomer(firstUploadedId)
      }
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setLoadingUpload(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  async function handleResetDataset() {
    setErrorMsg('')
    setUploadMsg('')
    try {
      const res = await fetch(`${API_BASE}/api/reset-dataset`, { method: 'POST' })
      const data = await res.json()
      setDataset(data.dataset)
      setUploadMsg('Switched back to built-in test dataset.')
      const firstId = data.dataset?.sample_customer_ids?.good_examples?.[0]
      if (firstId) {
        await screenCustomer(firstId)
      }
    } catch {
      setErrorMsg('Failed to reset dataset.')
    }
  }

  function handleFormSubmit(e) {
    e.preventDefault()
    screenCustomer(customerId)
  }

  const goodSamples = dataset?.sample_customer_ids?.good_examples || []
  const badSamples = dataset?.sample_customer_ids?.bad_examples || []
  const cutoffPercent = health?.threshold_percent ?? 16.78
  const gaugeWidth = prediction ? Math.min(100, Math.max(2, prediction.risk_percent)) : 0
  const cutoffPos = Math.min(98, Math.max(2, cutoffPercent))

  return (
    <>
      <div className="ambient-canvas" />
      <div className="app-shell">
        {/* Top Frosted Glass Header Pill */}
        <header className="topbar">
          <div className="brand">
            <div className="brand-icon">
              <ShieldCheck size={22} />
            </div>
            <div>
              <div className="brand-title">CreditShield AI</div>
              <div className="brand-sub">Point-of-Sale Bad Debt Risk Screening</div>
            </div>
          </div>

          <div className="topbar-pills">
            <div className={`pill-badge ${dataset?.is_uploaded ? 'active-upload' : ''}`}>
              <Database size={15} />
              <span>
                {dataset
                  ? `${dataset.is_uploaded ? 'Uploaded' : 'Built-in'}: ${dataset.total_customers.toLocaleString()} customers`
                  : 'Loading dataset...'}
              </span>
            </div>
            <div className="pill-badge model-pill">
              <Sparkles size={15} />
              <span>
                {health
                  ? `${health.model_name} · AUC ${health.test_metrics?.ROC_AUC ?? 0.7725} · Cutoff ${cutoffPercent}%`
                  : 'Connecting model...'}
              </span>
            </div>
          </div>
        </header>

        <div className="main-grid">
          {/* LEFT COLUMN: Lookup + Upload */}
          <div className="stack">
            {/* Customer ID Screening Card */}
            <section className="glass-card">
              <div className="card-header">
                <div className="card-title-wrap">
                  <div className="icon-bubble">
                    <Search size={19} />
                  </div>
                  <div>
                    <h2 className="card-title">Screen Customer ID</h2>
                    <p className="card-desc">
                      Instant credit risk check from active dataset
                    </p>
                  </div>
                </div>
              </div>

              <form className="search-pill-form" onSubmit={handleFormSubmit}>
                <input
                  type="text"
                  className="search-pill-input mono"
                  placeholder="Enter Customer ID (e.g. 3004226298)"
                  value={customerId}
                  onChange={(e) => setCustomerId(e.target.value)}
                />
                <button
                  type="submit"
                  className="btn-pill btn-primary"
                  disabled={loadingPredict}
                >
                  {loadingPredict ? 'Scoring...' : 'Predict'}
                </button>
              </form>

              {errorMsg && (
                <div className="alert-pill error">
                  <AlertTriangle size={16} />
                  <span>{errorMsg}</span>
                </div>
              )}

              <div className="sample-section">
                <div className="sample-label">Quick Sample — Good Profiles</div>
                <div className="chip-row">
                  {goodSamples.map((id) => (
                    <button
                      key={id}
                      type="button"
                      className="chip-btn chip-good mono"
                      onClick={() => screenCustomer(id)}
                    >
                      <CheckCircle2 size={13} />
                      {id}
                    </button>
                  ))}
                </div>
              </div>

              {badSamples.length > 0 && (
                <div className="sample-section">
                  <div className="sample-label">Quick Sample — Flagged Bad Profiles</div>
                  <div className="chip-row">
                    {badSamples.map((id) => (
                      <button
                        key={id}
                        type="button"
                        className="chip-btn chip-bad mono"
                        onClick={() => screenCustomer(id)}
                      >
                        <XCircle size={13} />
                        {id}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </section>

            {/* Dataset Upload Card */}
            <section className="glass-card">
              <div className="card-header">
                <div className="card-title-wrap">
                  <div className="icon-bubble sky">
                    <UploadCloud size={19} />
                  </div>
                  <div>
                    <h2 className="card-title">Upload Customer Dataset</h2>
                    <p className="card-desc">
                      Accepts .csv.gz, .csv, or .xlsx/.xlsm files
                    </p>
                  </div>
                </div>
              </div>

              <div
                className={`dropzone ${dragging ? 'dragging' : ''}`}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault()
                  setDragging(true)
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setDragging(false)
                  handleFileUpload(e.dataTransfer.files?.[0])
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".csv,.gz,.csv.gz,.xlsx,.xlsm"
                  style={{ display: 'none' }}
                  onChange={(e) => handleFileUpload(e.target.files?.[0])}
                />
                <div className="dropzone-icon">
                  <FileSpreadsheet size={22} />
                </div>
                <div className="dropzone-title">
                  {loadingUpload
                    ? 'Processing & scoring uploaded dataset...'
                    : 'Drop .csv.gz / .csv / .xlsx here, or click to browse'}
                </div>
                <div className="dropzone-sub">
                  Supports prebuilt 50-feature files, raw bureau datasets, or Customer ID lists
                </div>
              </div>

              {uploadMsg && (
                <div className="alert-pill success">
                  <CheckCircle2 size={16} />
                  <span>{uploadMsg}</span>
                </div>
              )}

              {dataset && (
                <>
                  <div className="mini-stats-grid">
                    <div className="mini-stat">
                      <div className="mini-stat-val">
                        {dataset.total_customers.toLocaleString()}
                      </div>
                      <div className="mini-stat-lbl">Total Rows</div>
                    </div>
                    <div className="mini-stat">
                      <div className="mini-stat-val" style={{ color: '#059669' }}>
                        {dataset.predicted_good.toLocaleString()}
                      </div>
                      <div className="mini-stat-lbl">Pred. Good</div>
                    </div>
                    <div className="mini-stat">
                      <div className="mini-stat-val" style={{ color: '#e11d48' }}>
                        {dataset.predicted_bad.toLocaleString()}
                      </div>
                      <div className="mini-stat-lbl">Pred. Bad</div>
                    </div>
                  </div>

                  <div className="action-row">
                    <a
                      href={`${API_BASE}/api/export-scored`}
                      className="btn-pill btn-glass"
                      style={{ textDecoration: 'none', flex: 1 }}
                    >
                      <Download size={15} />
                      Download Scored CSV
                    </a>
                    <a
                      href={`${API_BASE}/api/template-csv`}
                      className="btn-pill btn-glass"
                      style={{ textDecoration: 'none' }}
                    >
                      <FileSpreadsheet size={15} />
                      Sample Template
                    </a>
                    {dataset.is_uploaded && (
                      <button
                        type="button"
                        className="btn-pill btn-glass"
                        onClick={handleResetDataset}
                      >
                        <RotateCcw size={15} />
                        Reset
                      </button>
                    )}
                  </div>
                </>
              )}
            </section>
          </div>

          {/* RIGHT COLUMN: Prediction Result + Active Dataset Preview */}
          <div className="stack">
            {prediction ? (
              <section className={`result-card ${prediction.is_bad ? 'is-bad' : 'is-good'}`}>
                <div className="result-top">
                  <div>
                    <div className={`decision-pill ${prediction.is_bad ? 'bad' : 'good'}`}>
                      {prediction.is_bad ? <XCircle size={18} /> : <CheckCircle2 size={18} />}
                      <span>{prediction.decision}</span>
                    </div>
                    <h2 style={{ marginTop: 12, fontSize: '1.35rem', fontWeight: 800 }}>
                      Customer <span className="mono">#{prediction.customer_id}</span>
                    </h2>
                    <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: 3 }}>
                      Source: {prediction.found_in}
                    </p>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 8 }}>
                    <span className="tier-pill">
                      <Activity size={14} />
                      {prediction.risk_tier}
                    </span>
                    {prediction.actual_outcome && (
                      <span className="pill-badge">
                        Ground Truth: <strong>{prediction.actual_outcome}</strong>
                      </span>
                    )}
                  </div>
                </div>

                {/* Primary Metrics Trio */}
                <div className="metric-trio">
                  <div className="metric-box">
                    <div className="metric-box-label">Default Risk</div>
                    <div
                      className="metric-box-value"
                      style={{ color: prediction.is_bad ? '#e11d48' : '#059669' }}
                    >
                      {prediction.risk_percent}%
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-box-label">Confidence</div>
                    <div className="metric-box-value">{prediction.confidence}%</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-box-label">Model Cutoff</div>
                    <div className="metric-box-value">{prediction.threshold_percent}%</div>
                  </div>
                </div>

                {/* Smooth Risk Gauge */}
                <div className="gauge-wrap">
                  <div className="gauge-labels">
                    <span>0% (Safe)</span>
                    <span>
                      Operating Threshold: <strong>{prediction.threshold_percent}%</strong>
                    </span>
                    <span>100% (Default)</span>
                  </div>
                  <div className="gauge-track-outer">
                    <div
                      className="gauge-fill"
                      style={{
                        width: `${gaugeWidth}%`,
                        background: prediction.is_bad
                          ? 'linear-gradient(90deg, #fb7185, #e11d48)'
                          : 'linear-gradient(90deg, #34d399, #059669)',
                      }}
                    />
                    <div
                      className="gauge-cutoff"
                      style={{ left: `${cutoffPos}%` }}
                      title={`Cutoff ${prediction.threshold_percent}%`}
                    />
                  </div>
                </div>

                {/* Key Credit Signals */}
                {prediction.key_signals?.length > 0 && (
                  <div style={{ marginTop: 22 }}>
                    <div className="sample-label">Key Applicant Credit Signals</div>
                    <div className="signals-grid">
                      {prediction.key_signals.map((sig) => (
                        <div key={sig.feature} className="signal-tile">
                          <div className="signal-label">{sig.label}</div>
                          <div className="signal-value">{sig.value}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </section>
            ) : (
              <section className="glass-card">
                <p style={{ color: 'var(--text-muted)' }}>
                  Enter a Customer ID or upload a dataset to view risk predictions.
                </p>
              </section>
            )}

            {/* Active Dataset Preview Table (Top Flagged Risks — Click Any Row) */}
            {dataset?.preview_rows?.length > 0 && (
              <section className="glass-card">
                <div className="card-header" style={{ marginBottom: 8 }}>
                  <div>
                    <h3 className="card-title">
                      Highest-Risk Customers in Active Dataset
                    </h3>
                    <p className="card-desc">
                      Click any Customer ID row below to inspect their full risk profile
                    </p>
                  </div>
                  <span className="pill-badge">
                    Avg Risk: {dataset.avg_risk_percent}%
                  </span>
                </div>

                <div className="table-scroll">
                  <table className="glass-table">
                    <thead>
                      <tr>
                        <th>Customer ID</th>
                        <th>Default Risk</th>
                        <th>Decision</th>
                        <th>Risk Tier</th>
                        <th>Confidence</th>
                      </tr>
                    </thead>
                    <tbody>
                      {dataset.preview_rows.map((row) => (
                        <tr
                          key={row.customer_id}
                          onClick={() => screenCustomer(row.customer_id)}
                        >
                          <td className="mono">{row.customer_id}</td>
                          <td>{row.risk_percent}%</td>
                          <td>
                            <span
                              className={`status-chip ${
                                row.decision === 'Bad Profile' ? 'bad' : 'good'
                              }`}
                            >
                              {row.decision}
                            </span>
                          </td>
                          <td>{row.risk_tier}</td>
                          <td>{row.confidence}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </div>
        </div>
      </div>
    </>
  )
}
