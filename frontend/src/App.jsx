import { useEffect, useRef, useState } from 'react'
import gsap from 'gsap'
import { useGSAP } from '@gsap/react'
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Award,
  Check,
  ChevronDown,
  ChevronRight,
  Database,
  Download,
  Eye,
  FileSpreadsheet,
  Home,
  Landmark,
  Layers,
  RotateCcw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  UploadCloud,
  Wallet,
  X,
} from 'lucide-react'

gsap.registerPlugin(useGSAP)

const API_BASE = ''

function CustomDropdown({ id, value, options, onChange }) {
  const [open, setOpen] = useState(false)
  const [menuStyle, setMenuStyle] = useState(null)
  const wrapRef = useRef(null)

  const toggleOpen = () => {
    if (!open && wrapRef.current) {
      const rect = wrapRef.current.getBoundingClientRect()
      const spaceBelow = window.innerHeight - rect.bottom - 16
      const openUp = spaceBelow < 210 && rect.top > spaceBelow
      setMenuStyle({
        left: rect.left,
        width: rect.width,
        top: openUp ? undefined : rect.bottom + 6,
        bottom: openUp ? window.innerHeight - rect.top + 6 : undefined,
        maxHeight: Math.min(240, Math.max(120, openUp ? rect.top - 24 : spaceBelow)),
      })
    }
    setOpen((prev) => !prev)
  }

  useEffect(() => {
    if (!open) return
    const onPointerDown = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) {
        setOpen(false)
      }
    }
    const onKeyDown = (e) => {
      if (e.key === 'Escape') setOpen(false)
    }
    const onScroll = (e) => {
      if (wrapRef.current && e.target instanceof Node && wrapRef.current.contains(e.target)) {
        return
      }
      setOpen(false)
    }
    const onResize = () => setOpen(false)
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    window.addEventListener('resize', onResize)
    window.addEventListener('scroll', onScroll, true)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('resize', onResize)
      window.removeEventListener('scroll', onScroll, true)
    }
  }, [open])

  return (
    <div ref={wrapRef} className="custom-select-wrap">
      <button
        id={id}
        type="button"
        className={`custom-select-trigger ${open ? 'open' : ''}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={toggleOpen}
      >
        <span className="custom-select-value">{value}</span>
        <ChevronDown size={16} className={`custom-select-arrow ${open ? 'rotated' : ''}`} />
      </button>

      {open && menuStyle && (
        <div className="custom-select-menu" role="listbox" style={menuStyle}>
          {options.map((opt) => {
            const selected = opt === value
            return (
              <button
                key={opt}
                type="button"
                role="option"
                aria-selected={selected}
                className={`custom-select-option ${selected ? 'selected' : ''}`}
                onClick={() => {
                  onChange(opt)
                  setOpen(false)
                }}
              >
                <span className="custom-select-opt-label">{opt}</span>
                {selected && <Check size={14} className="custom-select-check" />}
              </button>
            )
          })}
        </div>
      )}
    </div>
  )
}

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
  const [showAllModal, setShowAllModal] = useState(false)
  const [showHighRiskModal, setShowHighRiskModal] = useState(false)
  const [showPreviewModal, setShowPreviewModal] = useState(false)
  const [previewData, setPreviewData] = useState(null)
  const [previewLoading, setPreviewLoading] = useState(false)
  const [previewQuery, setPreviewQuery] = useState('')
  const [previewOffset, setPreviewOffset] = useState(0)
  const [showManualModal, setShowManualModal] = useState(false)
  const [manualSchema, setManualSchema] = useState([])
  const [manualValues, setManualValues] = useState({})
  const [manualTab, setManualTab] = useState('Key Fields')
  const [manualQuery, setManualQuery] = useState('')
  const [manualApplicantId, setManualApplicantId] = useState('Manual Applicant')
  const [featureQuery, setFeatureQuery] = useState('')
  const [activeCategory, setActiveCategory] = useState('All')
  const fileInputRef = useRef(null)
  const customerInputRef = useRef(null)
  const appFrameRef = useRef(null)
  const modalsRef = useRef(null)

  async function fetchHealthAndInitial() {
    try {
      const [res, schemaRes] = await Promise.all([
        fetch(`${API_BASE}/api/health`),
        fetch(`${API_BASE}/api/manual-schema`),
      ])
      const data = await res.json()
      setHealth(data)
      setDataset(data.active_dataset)

      if (schemaRes.ok) {
        const sData = await schemaRes.json()
        const fields = sData.fields || []
        setManualSchema(fields)
        const initVals = {}
        fields.forEach((f) => {
          initVals[f.feature] = f.default_value
        })
        setManualValues(initVals)
      }

      const savedId = window.localStorage.getItem('creditshield_last_customer_id')
      if (savedId && data.active_dataset?.total_customers > 0) {
        setCustomerId(savedId)
        await screenCustomer(savedId)
      }
    } catch {
      setErrorMsg('Cannot reach the CreditShield AI backend service. Please refresh or try again shortly.')
    }
  }

  useEffect(() => {
    fetchHealthAndInitial()
  }, [])

  useEffect(() => {
    if (!showAllModal && !showHighRiskModal && !showPreviewModal && !showManualModal) return
    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        setShowAllModal(false)
        setShowHighRiskModal(false)
        setShowPreviewModal(false)
        setShowManualModal(false)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [showAllModal, showHighRiskModal, showPreviewModal, showManualModal])

  function resetManualDefaults() {
    const initVals = {}
    manualSchema.forEach((f) => {
      initVals[f.feature] = f.default_value
    })
    setManualValues(initVals)
    setManualApplicantId('Manual Applicant')
  }

  async function submitManualPrediction(e) {
    e.preventDefault()
    setErrorMsg('')
    setLoadingPredict(true)
    try {
      const res = await fetch(`${API_BASE}/api/predict-manual`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          applicant_id: manualApplicantId,
          features: manualValues,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Manual prediction failed.')
      }
      setPrediction(data)
      setShowManualModal(false)
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setLoadingPredict(false)
    }
  }

  async function loadDatasetPreview(nextOffset = 0, nextQuery = previewQuery) {
    setPreviewLoading(true)
    setErrorMsg('')
    try {
      const params = new URLSearchParams({
        offset: String(nextOffset),
        limit: '50',
        q: nextQuery,
      })
      const res = await fetch(`${API_BASE}/api/dataset-preview?${params.toString()}`)
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data.detail || 'Failed to load dataset preview.')
      }
      setPreviewData(data)
      setPreviewOffset(nextOffset)
      setShowPreviewModal(true)
    } catch (err) {
      setErrorMsg(err.message)
    } finally {
      setPreviewLoading(false)
    }
  }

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
      window.localStorage.setItem('creditshield_last_customer_id', cleanId)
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
      setPrediction(null)
      setCustomerId('')
      window.localStorage.removeItem('creditshield_last_customer_id')
      setUploadMsg('Dataset cleared. Upload a new .csv, .csv.gz, or .xlsx file.')
    } catch {
      setErrorMsg('Failed to clear dataset.')
    }
  }

  function handleFormSubmit(e) {
    e.preventDefault()
    screenCustomer(customerId)
  }

  const reviewPercent = health?.review_threshold ? health.review_threshold * 100 : 10
  const declinePercent = health?.decline_threshold ? health.decline_threshold * 100 : 20
  const tierKey = prediction?.tier_key || (prediction?.is_bad ? 'high' : 'low')

  // Equal-width 3-tier visual zones so labels sit strictly inside their threshold bounds
  const reviewTickPos = 33.333
  const declineTickPos = 66.667
  const riskFillWidth = (() => {
    if (!prediction) return 0
    const r = Math.min(100, Math.max(0, Number(prediction.risk_percent) || 0))
    if (r <= 0) return 0
    if (r <= reviewPercent) {
      return Math.max(2, (r / Math.max(0.1, reviewPercent)) * reviewTickPos)
    }
    if (r <= declinePercent) {
      return (
        reviewTickPos +
        ((r - reviewPercent) / Math.max(0.1, declinePercent - reviewPercent)) *
          (declineTickPos - reviewTickPos)
      )
    }
    return (
      declineTickPos +
      ((r - declinePercent) / Math.max(0.1, 100 - declinePercent)) *
        (100 - declineTickPos)
    )
  })()

  const signalMap = new Map(
    (prediction?.key_signals || []).map((sig) => [sig.feature, sig.value])
  )
  const signalVal = (feature) => signalMap.get(feature) ?? '—'
  const currentDefaultVal = signalVal('DEFAULT_AMT')
  const hasActiveDefault =
    currentDefaultVal !== '—' &&
    currentDefaultVal !== '$0' &&
    currentDefaultVal !== '0'

  const openAllInfoModal = () => {
    setFeatureQuery('')
    setActiveCategory('All')
    setShowAllModal(true)
  }

  const isBootLoading = !health && !errorMsg
  const isHeroLoading = isBootLoading || loadingPredict
  const renderSignalVal = (feature) =>
    isHeroLoading ? (
      <span className="skel-bar dark skel-val" aria-hidden="true" />
    ) : (
      signalVal(feature)
    )

  const predAnimKey = prediction
    ? `${prediction.customer_id}-${prediction.raw_risk}`
    : ''

  useGSAP(
    () => {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
      const mm = gsap.matchMedia()

      mm.add('(min-width: 769px)', () => {
        const tl = gsap.timeline({
          defaults: { ease: 'power3.out', clearProps: 'transform,opacity' },
        })
        tl.from('.side-rail', { x: -24, opacity: 0, duration: 0.45 })
          .from('.bento-topbar', { y: -16, opacity: 0, duration: 0.4 }, '-=0.3')
          .from(
            '.hero-card',
            { y: 22, opacity: 0, scale: 0.985, duration: 0.5 },
            '-=0.25'
          )
          .from(
            '.right-stack .cream-card',
            { y: 20, opacity: 0, duration: 0.45, stagger: 0.09 },
            '-=0.35'
          )
          .from(
            '.signals-bento .signal-group-card',
            { y: 22, opacity: 0, duration: 0.42, stagger: 0.08 },
            '-=0.3'
          )
      })

      mm.add('(max-width: 768px)', () => {
        const tl = gsap.timeline({
          defaults: { ease: 'power3.out', clearProps: 'transform,opacity' },
        })
        tl.from('.mobile-brand-shield', {
          scale: 0.72,
          rotate: -8,
          opacity: 0,
          duration: 0.42,
          ease: 'back.out(1.7)',
        })
          .from(
            '.bento-topbar .brand-text-wrap, .bento-topbar .topbar-meta',
            { y: -10, opacity: 0, duration: 0.35, stagger: 0.06 },
            '-=0.3'
          )
          .from(
            '.hero-card',
            { y: 26, scale: 0.96, opacity: 0, duration: 0.48 },
            '-=0.22'
          )
          .from(
            '.right-stack .cream-card',
            { y: 20, scale: 0.97, opacity: 0, duration: 0.42, stagger: 0.09 },
            '-=0.28'
          )
          .from(
            '.signals-bento',
            { y: 18, opacity: 0, duration: 0.38 },
            '-=0.24'
          )
          .from(
            '.signals-mobile-card',
            {
              y: 14,
              scale: 0.93,
              opacity: 0,
              duration: 0.36,
              stagger: 0.06,
              ease: 'back.out(1.25)',
            },
            '-=0.22'
          )
      })

      return () => mm.revert()
    },
    { scope: appFrameRef }
  )

  useGSAP(
    () => {
      if (
        (!isHeroLoading && !loadingUpload) ||
        window.matchMedia('(prefers-reduced-motion: reduce)').matches
      ) {
        return
      }
      gsap.fromTo(
        '.skel-pulse',
        { opacity: 0.55, scale: 0.985 },
        {
          opacity: 1,
          scale: 1,
          duration: 0.75,
          stagger: 0.08,
          repeat: -1,
          yoyo: true,
          ease: 'sine.inOut',
        }
      )
    },
    {
      scope: appFrameRef,
      dependencies: [isHeroLoading, loadingUpload],
      revertOnUpdate: true,
    }
  )

  useGSAP(
    () => {
      if (
        !prediction ||
        loadingPredict ||
        window.matchMedia('(prefers-reduced-motion: reduce)').matches
      ) {
        return
      }
      const tl = gsap.timeline({ defaults: { clearProps: 'transform,opacity' } })
      tl.from('.hero-left > *', {
        y: 12,
        opacity: 0,
        duration: 0.36,
        stagger: 0.05,
        ease: 'power2.out',
      })
        .from(
          '.hero-robot-gif',
          {
            y: 26,
            scale: 0.82,
            opacity: 0,
            duration: 0.54,
            ease: 'back.out(1.55)',
          },
          '-=0.32'
        )
        .from(
          '.hero-metric-item',
          {
            y: 10,
            opacity: 0,
            duration: 0.32,
            stagger: 0.06,
            ease: 'power2.out',
          },
          '-=0.36'
        )
        .from(
          '.signals-bento .signal-group-card, .signals-bento .signals-mobile-card',
          {
            y: 12,
            opacity: 0.4,
            duration: 0.35,
            stagger: 0.07,
            ease: 'power2.out',
          },
          '-=0.25'
        )
    },
    { scope: appFrameRef, dependencies: [predAnimKey, loadingPredict] }
  )

  useGSAP(
    () => {
      if (
        !prediction ||
        (tierKey !== 'low' && tierKey !== 'high') ||
        window.matchMedia('(prefers-reduced-motion: reduce)').matches
      ) {
        return
      }

      const solidLetters = gsap.utils.toArray('.hero-letter.starts-solid')
      const outlineLetters = gsap.utils.toArray('.hero-letter.starts-outline')
      if (!solidLetters.length || !outlineLetters.length) return

      const tl = gsap.timeline({
        repeat: -1,
        delay: 3.5,
        repeatDelay: 3.5,
      })

      tl.to(
        solidLetters,
        {
          '--fill-a': 0,
          '--stroke-a': 1,
          duration: 0.65,
          ease: 'power2.inOut',
        },
        0
      )
        .to(
          outlineLetters,
          {
            '--fill-a': 1,
            '--stroke-a': 0,
            duration: 0.65,
            ease: 'power2.inOut',
          },
          0
        )
        .to(
          outlineLetters,
          {
            scale: 1.06,
            duration: 0.24,
            yoyo: true,
            repeat: 1,
            ease: 'power2.out',
          },
          0.22
        )
        .to(
          outlineLetters,
          {
            '--fill-a': 0,
            '--stroke-a': 1,
            duration: 0.65,
            ease: 'power2.inOut',
          },
          '+=3.5'
        )
        .to(
          solidLetters,
          {
            '--fill-a': 1,
            '--stroke-a': 0,
            duration: 0.65,
            ease: 'power2.inOut',
          },
          '<'
        )
        .to(
          solidLetters,
          {
            scale: 1.06,
            duration: 0.24,
            yoyo: true,
            repeat: 1,
            ease: 'power2.out',
          },
          '<0.22'
        )
    },
    {
      scope: appFrameRef,
      dependencies: [predAnimKey, tierKey],
      revertOnUpdate: true,
    }
  )

  useGSAP(
    () => {
      if (
        !dataset?.total_customers ||
        window.matchMedia('(prefers-reduced-motion: reduce)').matches
      ) {
        return
      }
      gsap.from('.dataset-stat', {
        y: 12,
        scale: 0.94,
        opacity: 0,
        duration: 0.36,
        stagger: 0.07,
        ease: 'back.out(1.3)',
        clearProps: 'transform,opacity',
      })
    },
    {
      scope: appFrameRef,
      dependencies: [dataset?.filename, dataset?.total_customers],
    }
  )

  useGSAP(
    () => {
      if (
        (!showAllModal &&
          !showHighRiskModal &&
          !showPreviewModal &&
          !showManualModal) ||
        window.matchMedia('(prefers-reduced-motion: reduce)').matches
      ) {
        return
      }
      gsap.from('.modal-backdrop', {
        opacity: 0,
        duration: 0.2,
        ease: 'power1.out',
        clearProps: 'opacity',
      })
      gsap.from('.modal-glass', {
        y: 20,
        scale: 0.96,
        opacity: 0,
        duration: 0.32,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
      })
    },
    {
      scope: modalsRef,
      dependencies: [
        showAllModal,
        showHighRiskModal,
        showPreviewModal,
        showManualModal,
      ],
    }
  )

  return (
    <>
      <div className="ambient-canvas" />
      <div ref={appFrameRef} className="app-frame">
        {/* Left Vertical Side Navbar */}
        <aside className="side-rail" aria-label="Primary navigation">
          <button
            type="button"
            className="side-rail-brand"
            title="CreditShield AI"
            onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
          >
            <ShieldCheck size={21} />
          </button>

          <nav className="side-rail-nav">
            <button
              type="button"
              className={`side-rail-btn ${
                !showManualModal && !showPreviewModal && !showHighRiskModal && !showAllModal
                  ? 'active'
                  : ''
              }`}
              data-tooltip="Risk Overview"
              aria-label="Risk Overview"
              onClick={() => {
                setShowManualModal(false)
                setShowPreviewModal(false)
                setShowHighRiskModal(false)
                setShowAllModal(false)
                window.scrollTo({ top: 0, behavior: 'smooth' })
              }}
            >
              <Home size={19} />
            </button>

            <button
              type="button"
              className="side-rail-btn"
              data-tooltip="Screen Customer ID"
              aria-label="Screen Customer ID"
              onClick={() => {
                customerInputRef.current?.focus()
                customerInputRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
              }}
            >
              <Search size={19} />
            </button>

            <button
              type="button"
              className={`side-rail-btn ${showManualModal ? 'active' : ''}`}
              data-tooltip="Manual entry"
              aria-label="Manual entry"
              onClick={() => {
                setManualQuery('')
                setShowManualModal(true)
              }}
            >
              <SlidersHorizontal size={19} />
            </button>

            <button
              type="button"
              className="side-rail-btn"
              data-tooltip="Upload Dataset"
              aria-label="Upload Dataset"
              onClick={() => fileInputRef.current?.click()}
            >
              <UploadCloud size={19} />
            </button>

            <button
              type="button"
              className={`side-rail-btn ${showPreviewModal ? 'active' : ''}`}
              data-tooltip="Preview Dataset"
              aria-label="Preview Dataset"
              disabled={!dataset || dataset.total_customers === 0}
              onClick={() => {
                setPreviewQuery('')
                loadDatasetPreview(0, '')
              }}
            >
              <FileSpreadsheet size={19} />
            </button>

            <button
              type="button"
              className={`side-rail-btn ${showHighRiskModal ? 'active' : ''}`}
              data-tooltip="Top Risk Customers"
              aria-label="Top Risk Customers"
              disabled={!dataset?.preview_rows?.length}
              onClick={() => setShowHighRiskModal(true)}
            >
              <Eye size={19} />
            </button>

            <button
              type="button"
              className={`side-rail-btn ${showAllModal ? 'active' : ''}`}
              data-tooltip="All Credit Signals"
              aria-label="All Credit Signals"
              disabled={!prediction?.all_features?.length}
              onClick={openAllInfoModal}
            >
              <Layers size={19} />
            </button>
          </nav>

          <div className="side-rail-footer">
            <a
              href={dataset?.total_customers > 0 ? `${API_BASE}/api/export-scored` : undefined}
              className={`side-rail-btn ${!dataset || dataset.total_customers === 0 ? 'disabled' : ''}`}
              data-tooltip="Export Risk Report"
              aria-label="Export Risk Report"
              onClick={(e) => {
                if (!dataset || dataset.total_customers === 0) e.preventDefault()
              }}
            >
              <Download size={19} />
            </a>

            <button
              type="button"
              className="side-rail-btn danger"
              data-tooltip="Clear Dataset"
              aria-label="Clear Dataset"
              disabled={!dataset || dataset.total_customers === 0}
              onClick={handleResetDataset}
            >
              <RotateCcw size={18} />
            </button>
          </div>
        </aside>

        <div className="app-shell">
          {/* Top Dark Bento Header */}
          <header className="bento-topbar">
            <div className="brand">
              <button
                type="button"
                className="mobile-brand-shield"
                aria-label="CreditShield AI"
                onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
              >
                <ShieldCheck size={20} />
              </button>
              <span className="mobile-brand-divider" aria-hidden="true" />
              <div className="brand-text-wrap">
                <div className="brand-title">CreditShield AI</div>
                <div className="brand-sub">Point-of-Sale Bad Debt Risk Screening</div>
                <div className="mobile-brand-meta">
                  {isBootLoading ? (
                    <span className="skel-bar dark skel-meta" aria-hidden="true" />
                  ) : health ? (
                    `CatBoost · Accuracy ${((health.test_metrics?.Accuracy ?? 0.8881) * 100).toFixed(2)}%`
                  ) : (
                    'Backend offline'
                  )}
                </div>
              </div>
            </div>

          <div className="topbar-meta">
            <span className="topbar-model-text">
              {isBootLoading ? (
                <span className="skel-bar dark skel-meta" aria-hidden="true" />
              ) : health ? (
                `CatBoost · Accuracy ${((health.test_metrics?.Accuracy ?? 0.8881) * 100).toFixed(2)}%`
              ) : (
                'Backend offline'
              )}
            </span>
            <span className="topbar-divider" />
            <div className={`topbar-status-pill ${dataset?.is_uploaded ? 'uploaded' : ''}`}>
              <Database size={14} />
              <span className="topbar-status-desktop">
                {isBootLoading
                  ? 'Connecting...'
                  : dataset?.total_customers > 0
                  ? `Uploaded: ${dataset.total_customers.toLocaleString()} customers`
                  : 'No dataset uploaded'}
              </span>
              <span className="topbar-status-mobile">
                {isBootLoading
                  ? 'Loading...'
                  : dataset?.total_customers > 0
                  ? `${dataset.total_customers.toLocaleString()} rows`
                  : 'No file'}
              </span>
            </div>
          </div>
        </header>

        {/* Top Bento Row: Hero Card (left) + Lookup & Dataset Cards (right) */}
        <div className="bento-top-grid">
          {/* Left Hero Assessment Card */}
          <section
            className={`hero-card ${
              isHeroLoading ? 'tone-idle is-loading' : prediction ? `tone-${tierKey}` : 'tone-idle'
            }`}
          >
            <div className="hero-main-split">
              {isHeroLoading ? (
                <>
                  <div className="hero-left skel-pulse" aria-busy="true" aria-label="Loading credit assessment">
                    <div className="skel-bar skel-id" />
                    <div className="skel-bar skel-headline" />
                    <div className="skel-bar skel-sub" />
                    <div className="skel-bar skel-sub short" />
                    <div className="skel-bar skel-pill" />
                  </div>
                  <div className="hero-robot-slot">
                    <div className="skel-robot-orb skel-pulse" aria-hidden="true" />
                  </div>
                </>
              ) : (
                <>
                  <div className="hero-left">
                    <div className="hero-id-row">
                      <span className="hero-customer-id mono">
                        {prediction
                          ? `Customer #${prediction.customer_id}`
                          : 'Credit Risk Screening'}
                      </span>
                      {prediction?.actual_outcome && (
                        <span
                          className={`truth-pill ${
                            prediction.actual_outcome.toLowerCase() === 'good'
                              ? 'good'
                              : 'bad'
                          }`}
                        >
                          Ground Truth: {prediction.actual_outcome}
                        </span>
                      )}
                    </div>

                    <h1 className={`hero-headline ${prediction ? `is-${tierKey}` : ''}`}>
                      {!prediction ? (
                        'Ready to screen'
                      ) : tierKey === 'low' ? (
                        <>
                          <span className="hero-letter starts-solid is-low">G</span>
                          <span className="hero-letter starts-outline is-low">OO</span>
                          <span className="hero-letter starts-solid is-low">D</span>{' '}
                          <span className="hero-word-profile">PROFILE</span>
                        </>
                      ) : tierKey === 'high' ? (
                        <>
                          <span className="hero-letter starts-solid is-high">B</span>
                          <span className="hero-letter starts-outline is-high">A</span>
                          <span className="hero-letter starts-solid is-high">D</span>{' '}
                          <span className="hero-word-profile">PROFILE</span>
                        </>
                      ) : (
                        'MANUAL REVIEW'
                      )}
                    </h1>

                    <p className="hero-subtitle">
                      {prediction
                        ? prediction.recommended_action || prediction.decision
                        : 'Enter a Customer ID or upload a customer dataset on the right to evaluate point-of-sale bad debt risk.'}
                    </p>

                    <button
                      type="button"
                      className="hero-cta-pill"
                      onClick={() => {
                        if (prediction?.all_features?.length > 0) {
                          openAllInfoModal()
                        } else {
                          setManualQuery('')
                          setShowManualModal(true)
                        }
                      }}
                    >
                      <span>{prediction ? 'View assessment' : 'Manual entry'}</span>
                      <ArrowUpRight size={16} />
                    </button>
                  </div>

                  {/* Robot visual slot (renders Bad, Manual Review, or Good prediction GIF with 3D pop-out) */}
                  <div className="hero-robot-slot">
                    {prediction && tierKey === 'high' && (
                      <img
                        src="/GIF%20PREDICTIONS/creditshield-bad.gif"
                        alt="High default risk robot alert"
                        className="hero-robot-gif"
                      />
                    )}
                    {prediction && tierKey === 'medium' && (
                      <img
                        src="/GIF%20PREDICTIONS/manual-review.gif"
                        alt="Manual review robot assessment"
                        className="hero-robot-gif"
                      />
                    )}
                    {prediction && tierKey === 'low' && (
                      <img
                        src="/GIF%20PREDICTIONS/good-reaction.gif"
                        alt="Low default risk robot approval"
                        className="hero-robot-gif"
                      />
                    )}
                  </div>
                </>
              )}
            </div>

            {/* Bottom Frosted Metrics Strip */}
            <div className="hero-metrics-bar">
              <div className="hero-metrics-top">
                <div className="hero-metric-item">
                  <div className={`hero-metric-val ${prediction ? `is-${tierKey}` : ''}`}>
                    {isHeroLoading ? (
                      <span className="skel-bar skel-metric" aria-hidden="true" />
                    ) : prediction ? (
                      `${prediction.risk_percent}%`
                    ) : (
                      '—'
                    )}
                  </div>
                  <div className="hero-metric-lbl">
                    <Activity size={13} />
                    <span>Default risk</span>
                  </div>
                </div>

                <div className="hero-metric-item">
                  <div className="hero-metric-val">
                    {isHeroLoading ? (
                      <span className="skel-bar skel-metric" aria-hidden="true" />
                    ) : prediction ? (
                      `${prediction.confidence}%`
                    ) : (
                      '—'
                    )}
                  </div>
                  <div className="hero-metric-lbl">
                    <Layers size={13} />
                    <span>Confidence</span>
                  </div>
                </div>

                <div className="hero-metric-item">
                  <div className="hero-metric-val">
                    {isBootLoading ? (
                      <span className="skel-bar skel-metric" aria-hidden="true" />
                    ) : (
                      `${declinePercent}%`
                    )}
                  </div>
                  <div className="hero-metric-lbl">
                    <SlidersHorizontal size={13} />
                    <span>Threshold</span>
                  </div>
                </div>

                <button
                  type="button"
                  className="hero-arrow-btn"
                  onClick={() => {
                    if (prediction?.all_features?.length > 0) {
                      openAllInfoModal()
                    } else {
                      setManualQuery('')
                      setShowManualModal(true)
                    }
                  }}
                  aria-label="Inspect full applicant assessment"
                >
                  <ChevronRight size={18} />
                </button>
              </div>

              <div className="hero-progress-wrap">
                <div className="hero-progress-labels">
                  <span>&lt;{reviewPercent}% Good</span>
                  <span>
                    {reviewPercent}–{declinePercent}% Manual Review
                  </span>
                  <span>&gt;={declinePercent}% Bad</span>
                </div>
                <div className="hero-progress-track">
                  <div
                    className={`hero-progress-fill is-${tierKey}`}
                    style={{ width: `${riskFillWidth}%` }}
                  />
                  <div
                    className="hero-progress-tick review"
                    style={{ left: `${reviewTickPos}%` }}
                    title={`Manual Review threshold (${reviewPercent}%)`}
                  />
                  <div
                    className="hero-progress-tick decline"
                    style={{ left: `${declineTickPos}%` }}
                    title={`Bad threshold (${declinePercent}%)`}
                  />
                </div>
              </div>
            </div>
          </section>

          {/* Right Stack: Two Warm Cream Cards */}
          <div className="right-stack">
            {/* Card 1: Screen Customer ID */}
            <section className="cream-card">
              <div className="cream-card-head">
                <div className="cream-title-row">
                  <div className="cream-icon-badge">
                    <Search size={17} />
                  </div>
                  <div>
                    <h2 className="cream-card-title">Screen Customer ID</h2>
                    <p className="cream-card-sub">
                      Instant credit risk check from active dataset
                    </p>
                  </div>
                </div>
              </div>

              <form className="search-pill-form" onSubmit={handleFormSubmit}>
                <input
                  ref={customerInputRef}
                  type="text"
                  className="search-pill-input mono"
                  placeholder={
                    dataset?.total_customers > 0
                      ? 'Enter Customer ID'
                      : 'Upload a dataset below first...'
                  }
                  value={customerId}
                  onChange={(e) => setCustomerId(e.target.value)}
                  disabled={!dataset || dataset.total_customers === 0}
                />
                <button
                  type="submit"
                  className="btn-pill btn-cognac"
                  disabled={loadingPredict || !dataset || dataset.total_customers === 0}
                >
                  {loadingPredict ? 'Scoring...' : 'Predict'}
                </button>
              </form>

              {errorMsg && (
                <div className="alert-pill error">
                  <AlertTriangle size={15} />
                  <span>{errorMsg}</span>
                </div>
              )}
            </section>

            {/* Card 2: Customer Dataset */}
            <section className="cream-card">
              <div className="cream-card-head">
                <div className="cream-title-row">
                  <div className="cream-icon-badge">
                    <UploadCloud size={17} />
                  </div>
                  <div>
                    <h2 className="cream-card-title">Customer dataset</h2>
                    <p className="cream-card-sub">
                      {dataset?.total_customers > 0
                        ? `${dataset.total_customers.toLocaleString()} customers · ${dataset.source_name}`
                        : 'Accepts .csv.gz, .csv, or .xlsx/.xlsm files'}
                    </p>
                  </div>
                </div>

                {dataset?.total_customers > 0 && !loadingUpload && (
                  <button
                    type="button"
                    className="btn-pill btn-cream-outline"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    Replace
                  </button>
                )}
              </div>

              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,.gz,.csv.gz,.xlsx,.xlsm"
                style={{ display: 'none' }}
                onChange={(e) => handleFileUpload(e.target.files?.[0])}
              />

              {isBootLoading || loadingUpload ? (
                <div className="dataset-skeleton-box skel-pulse" aria-busy="true" aria-label="Loading dataset summary">
                  <div className="dataset-trio">
                    <div className="dataset-stat">
                      <div className="skel-bar skel-stat-num" />
                      <div className="skel-bar skel-stat-lbl" />
                    </div>
                    <div className="dataset-stat">
                      <div className="skel-bar skel-stat-num" />
                      <div className="skel-bar skel-stat-lbl" />
                    </div>
                    <div className="dataset-stat">
                      <div className="skel-bar skel-stat-num" />
                      <div className="skel-bar skel-stat-lbl" />
                    </div>
                  </div>
                  <div className="dataset-actions-2col">
                    <div className="skel-bar skel-btn" />
                    <div className="skel-bar skel-btn" />
                  </div>
                  <div className="dataset-skeleton-caption">
                    {loadingUpload
                      ? 'Processing & scoring uploaded dataset...'
                      : 'Checking active dataset cache...'}
                  </div>
                </div>
              ) : !(dataset && dataset.total_customers > 0) ? (
                <>
                  <div
                    className={`dataset-drop-compact is-attention ${dragging ? 'dragging' : ''}`}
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
                    <div className="drop-icon-pill" aria-hidden="true">
                      <UploadCloud size={17} />
                    </div>
                    <div className="dataset-drop-title">
                      Drop .csv.gz / .csv / .xlsx here, or click to browse
                    </div>
                    <div className="dataset-drop-sub">
                      Supports prebuilt 50-feature files, raw bureau datasets, or Customer ID lists
                    </div>
                  </div>

                  <button
                    type="button"
                    className="btn-pill btn-manual-cta"
                    onClick={() => {
                      setManualQuery('')
                      setShowManualModal(true)
                    }}
                  >
                    <SlidersHorizontal size={15} />
                    <span>Manual entry +</span>
                  </button>
                </>
              ) : (
                <>
                  <div className="dataset-trio">
                    <div className="dataset-stat">
                      <div className="dataset-stat-val" style={{ color: '#0f7b56' }}>
                        {(dataset.tiers?.low ?? dataset.predicted_good ?? 0).toLocaleString()}
                      </div>
                      <div className="dataset-stat-lbl">Good</div>
                    </div>
                    <div className="dataset-stat">
                      <div className="dataset-stat-val" style={{ color: '#c96f13' }}>
                        {(dataset.tiers?.medium ?? dataset.predicted_review ?? 0).toLocaleString()}
                      </div>
                      <div className="dataset-stat-lbl">Review</div>
                    </div>
                    <div className="dataset-stat">
                      <div className="dataset-stat-val" style={{ color: '#d92648' }}>
                        {(dataset.tiers?.high ?? dataset.predicted_bad ?? 0).toLocaleString()}
                      </div>
                      <div className="dataset-stat-lbl">Bad</div>
                    </div>
                  </div>

                  <div className="dataset-actions-2col">
                    <button
                      type="button"
                      className="btn-pill btn-cream-outline"
                      onClick={() => {
                        setPreviewQuery('')
                        loadDatasetPreview(0, '')
                      }}
                    >
                      <FileSpreadsheet size={15} />
                      Preview dataset
                    </button>
                    <a
                      href={`${API_BASE}/api/export-scored`}
                      className="btn-pill btn-cream-outline"
                    >
                      <Download size={15} />
                      Export report
                    </a>
                  </div>

                  <div className="dataset-sub-actions">
                    {dataset.preview_rows?.length > 0 && (
                      <button
                        type="button"
                        className="btn-pill btn-cream-outline"
                        onClick={() => setShowHighRiskModal(true)}
                      >
                        <Eye size={14} />
                        Top Risk Customers
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn-pill btn-cream-outline"
                      onClick={() => {
                        setManualQuery('')
                        setShowManualModal(true)
                      }}
                    >
                      <SlidersHorizontal size={14} />
                      Manual entry +
                    </button>
                    <button
                      type="button"
                      className="btn-pill btn-danger-soft"
                      onClick={handleResetDataset}
                    >
                      <RotateCcw size={14} />
                      Clear
                    </button>
                  </div>
                </>
              )}
            </section>
          </div>
        </div>

        {/* Bottom Dark Bento Section: Key Applicant Credit Signals */}
        <section className="signals-bento">
          <div className="signals-bento-head">
            <h2 className="signals-bento-title">
              <span className="signals-title-desktop">Key applicant credit signals</span>
              <span className="signals-title-mobile">Credit signals</span>
            </h2>
            {prediction?.all_features?.length > 0 && (
              <button
                type="button"
                className="btn-cream-pill"
                onClick={openAllInfoModal}
              >
                <span className="signals-cta-desktop">
                  View all information ({prediction.all_features.length})
                </span>
                <span className="signals-cta-mobile">
                  View all ({prediction.all_features.length})
                </span>
                <ArrowUpRight size={15} />
              </button>
            )}
          </div>

          {/* Mobile 2x2 Compact Signal Cards (hidden on desktop) */}
          <div className="signals-mobile-grid">
            <div className="signals-mobile-card">
              <div className="signal-mobile-icon">
                <Layers size={18} />
              </div>
              <div className="signal-mobile-meta">
                <div className="signal-mobile-key">Risk score</div>
                <div className="signal-mobile-val">{renderSignalVal('RISK_SCORE')}</div>
              </div>
            </div>

            <div className="signals-mobile-card">
              <div className="signal-mobile-icon">
                <Landmark size={18} />
              </div>
              <div className="signal-mobile-meta">
                <div className="signal-mobile-key">Bureau score</div>
                <div className="signal-mobile-val">{renderSignalVal('SCORE_CR22')}</div>
              </div>
            </div>

            <div className="signals-mobile-card">
              <div className="signal-mobile-icon">
                <Award size={18} />
              </div>
              <div className="signal-mobile-meta">
                <div className="signal-mobile-key">Credit rating</div>
                <div className="signal-mobile-val">{renderSignalVal('NO_SCORE')}</div>
              </div>
            </div>

            <div className="signals-mobile-card">
              <div className="signal-mobile-icon">
                <Wallet size={18} />
              </div>
              <div className="signal-mobile-meta">
                <div className="signal-mobile-key">Current default</div>
                <div className={`signal-mobile-val ${!isHeroLoading && hasActiveDefault ? 'danger' : ''}`}>
                  {isHeroLoading ? (
                    <span className="skel-bar dark skel-val" aria-hidden="true" />
                  ) : (
                    currentDefaultVal
                  )}
                </div>
              </div>
            </div>
          </div>

          <div className="signals-3col">
            <div className="signal-group-card">
              <div className="signal-group-head">
                <div className="signal-group-icon lavender">
                  <Layers size={18} />
                </div>
                <div className="signal-group-title">Credit profile</div>
              </div>
              <div className="signal-kv-list">
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Risk score</span>
                  <span className="signal-kv-val">{renderSignalVal('RISK_SCORE')}</span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Bureau score (CR22)</span>
                  <span className="signal-kv-val">{renderSignalVal('SCORE_CR22')}</span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Credit rating (CR21)</span>
                  <span className="signal-kv-val">{renderSignalVal('NO_SCORE')}</span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Enquiries (12M)</span>
                  <span className="signal-kv-val">{renderSignalVal('ENQUIRIES_12M')}</span>
                </div>
              </div>
            </div>

            <div className="signal-group-card">
              <div className="signal-group-head">
                <div className="signal-group-icon peach">
                  <Wallet size={18} />
                </div>
                <div className="signal-group-title">Financial exposure</div>
              </div>
              <div className="signal-kv-list">
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Current default</span>
                  <span className={`signal-kv-val ${!isHeroLoading && hasActiveDefault ? 'danger' : ''}`}>
                    {isHeroLoading ? (
                      <span className="skel-bar dark skel-val" aria-hidden="true" />
                    ) : (
                      currentDefaultVal
                    )}
                  </span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Loan exposure</span>
                  <span className="signal-kv-val">{renderSignalVal('TOTAL_LOAN_AMT_CR22')}</span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Oldest account</span>
                  <span className="signal-kv-val">{renderSignalVal('NO_MONTHS_OLDEST_ACCOUNT')}</span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Employment tenure</span>
                  <span className="signal-kv-val">{renderSignalVal('EMPLOYED_NO_MTHS')}</span>
                </div>
              </div>
            </div>

            <div className="signal-group-card">
              <div className="signal-group-head">
                <div className="signal-group-icon sage">
                  <Home size={18} />
                </div>
                <div className="signal-group-title">Applicant details</div>
              </div>
              <div className="signal-kv-list">
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Housing</span>
                  <span className="signal-kv-val">{renderSignalVal('RESIDENTIAL')}</span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Time at address</span>
                  <span className="signal-kv-val">{renderSignalVal('NO_ADDRESS_AT_MONTHS')}</span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Document type</span>
                  <span className="signal-kv-val">{renderSignalVal('DOC_TYPE')}</span>
                </div>
                <div className="signal-kv-row">
                  <span className="signal-kv-key">Residency</span>
                  <span className="signal-kv-val">{renderSignalVal('VISA_TYPE')}</span>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
      </div>

      <div ref={modalsRef}>
      {/* Separate Popup Modal for Manual Applicant Feature Entry */}
      {showManualModal && (
        <div
          className="modal-backdrop"
          onClick={() => setShowManualModal(false)}
        >
          <div
            className="modal-glass modal-wide"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <div>
                <h2 className="cream-card-title" style={{ fontSize: '1.2rem' }}>
                  Manual Applicant Screening (Live Model Prediction)
                </h2>
                <p className="cream-card-sub">
                  Select categories from dropdowns and enter numerical values (unmodified fields use training medians)
                </p>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setShowManualModal(false)}
                aria-label="Close popup"
              >
                <X size={18} />
              </button>
            </div>

            <form
              onSubmit={submitManualPrediction}
              style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}
            >
              <div className="modal-controls">
                <div className="manual-search-row">
                  <input
                    type="text"
                    className="manual-input mono"
                    placeholder="Applicant Label / ID"
                    value={manualApplicantId}
                    onChange={(e) => setManualApplicantId(e.target.value)}
                  />
                  <div className="search-pill-form" style={{ padding: '6px 14px', background: '#ffffff' }}>
                    <Search size={16} color="#64748b" />
                    <input
                      type="text"
                      className="search-pill-input"
                      placeholder="Filter features by name (e.g. Score, Loan, Visa, Default)..."
                      value={manualQuery}
                      onChange={(e) => setManualQuery(e.target.value)}
                    />
                  </div>
                </div>

                <div className="modal-tabs">
                  {[
                    'Key Fields',
                    'All',
                    ...Array.from(new Set(manualSchema.map((f) => f.category))),
                  ].map((tab) => {
                    const count =
                      tab === 'Key Fields'
                        ? manualSchema.filter((f) => f.is_key).length
                        : tab === 'All'
                        ? manualSchema.length
                        : manualSchema.filter((f) => f.category === tab).length
                    return (
                      <button
                        key={tab}
                        type="button"
                        className={`modal-tab-pill ${manualTab === tab ? 'active' : ''}`}
                        onClick={() => setManualTab(tab)}
                      >
                        {tab} ({count})
                      </button>
                    )
                  })}
                </div>
              </div>

              <div className="manual-grid">
                {manualSchema
                  .filter((item) => {
                    const q = manualQuery.trim().toLowerCase()
                    if (q) {
                      return (
                        item.label.toLowerCase().includes(q) ||
                        item.feature.toLowerCase().includes(q) ||
                        item.category.toLowerCase().includes(q)
                      )
                    }
                    if (manualTab === 'Key Fields') return item.is_key
                    if (manualTab === 'All') return true
                    return item.category === manualTab
                  })
                  .map((item) => (
                    <div key={item.feature} className="manual-field-card">
                      <div className="manual-field-top">
                        <label className="manual-field-label" htmlFor={`manual-${item.feature}`}>
                          {item.label}
                        </label>
                        <span className="modal-cat-tag">
                          {item.type === 'categorical' ? 'Dropdown' : item.category}
                        </span>
                      </div>

                      {item.type === 'categorical' ? (
                        <CustomDropdown
                          id={`manual-${item.feature}`}
                          value={manualValues[item.feature] ?? item.default_value}
                          options={item.options || []}
                          onChange={(val) =>
                            setManualValues((prev) => ({
                              ...prev,
                              [item.feature]: val,
                            }))
                          }
                        />
                      ) : (
                        <input
                          id={`manual-${item.feature}`}
                          type="number"
                          step="any"
                          className="manual-input mono"
                          value={manualValues[item.feature] ?? ''}
                          onChange={(e) =>
                            setManualValues((prev) => ({
                              ...prev,
                              [item.feature]: e.target.value,
                            }))
                          }
                        />
                      )}
                      <div className="modal-feature-code mono">{item.feature}</div>
                    </div>
                  ))}
              </div>

              <div className="modal-footer-bar">
                <button
                  type="button"
                  className="btn-pill btn-cream-outline"
                  onClick={resetManualDefaults}
                >
                  <RotateCcw size={15} />
                  Reset Defaults
                </button>
                <button
                  type="submit"
                  className="btn-pill btn-cognac"
                  disabled={loadingPredict}
                >
                  {loadingPredict ? 'Scoring...' : 'Predict Applicant Risk'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Separate Popup Modal for Uploaded Raw Dataset Tabular Preview */}
      {showPreviewModal && (
        <div
          className="modal-backdrop"
          onClick={() => setShowPreviewModal(false)}
        >
          <div
            className="modal-glass modal-wide"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <div>
                <h2 className="cream-card-title" style={{ fontSize: '1.2rem' }}>
                  Uploaded Dataset Preview — {previewData?.source_name || dataset?.source_name}
                </h2>
                <p className="cream-card-sub">
                  Raw uploaded observations &amp; columns ({previewData?.total_rows?.toLocaleString() || 0}{' '}
                  rows × {previewData?.total_columns || 0} columns)
                </p>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setShowPreviewModal(false)}
                aria-label="Close popup"
              >
                <X size={18} />
              </button>
            </div>

            <div className="modal-controls">
              <form
                className="search-pill-form"
                style={{ padding: '6px 6px 6px 16px', background: '#ffffff' }}
                onSubmit={(e) => {
                  e.preventDefault()
                  loadDatasetPreview(0, previewQuery)
                }}
              >
                <Search size={16} color="#64748b" />
                <input
                  type="text"
                  className="search-pill-input"
                  placeholder="Search uploaded rows (e.g. Customer ID, Good, Bad, Passport)..."
                  value={previewQuery}
                  onChange={(e) => setPreviewQuery(e.target.value)}
                />
                <button type="submit" className="btn-pill btn-cognac" disabled={previewLoading}>
                  {previewLoading ? 'Loading...' : 'Search'}
                </button>
              </form>
            </div>

            <div className="preview-table-wrap">
              <table className="preview-table">
                <thead>
                  <tr>
                    <th>#</th>
                    {(previewData?.columns || []).map((col) => (
                      <th key={col} className="mono">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {previewLoading ? (
                    Array.from({ length: 6 }).map((_, rIdx) => (
                      <tr key={`skel-${rIdx}`} className="skel-row">
                        {Array.from({
                          length: Math.max(5, Math.min(8, (previewData?.columns?.length || 4) + 1)),
                        }).map((__, cIdx) => (
                          <td key={cIdx}>
                            <span className="skel-bar skel-cell" aria-hidden="true" />
                          </td>
                        ))}
                      </tr>
                    ))
                  ) : (
                    <>
                      {(previewData?.rows || []).map((row, idx) => (
                        <tr key={idx}>
                          <td className="mono" style={{ color: '#64748b' }}>
                            {previewOffset + idx + 1}
                          </td>
                          {(previewData?.columns || []).map((col) => (
                            <td key={col}>{String(row[col] ?? '—')}</td>
                          ))}
                        </tr>
                      ))}
                      {(!previewData?.rows || previewData.rows.length === 0) && (
                        <tr>
                          <td
                            colSpan={(previewData?.columns?.length || 0) + 1}
                            style={{ textAlign: 'center', padding: 24, color: '#64748b' }}
                          >
                            No matching rows found in the uploaded dataset.
                          </td>
                        </tr>
                      )}
                    </>
                  )}
                </tbody>
              </table>
            </div>

            <div className="modal-footer-bar">
              <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                <span className="pill-badge">
                  Showing {previewData?.filtered_rows ? previewOffset + 1 : 0}–
                  {Math.min(previewOffset + (previewData?.limit || 50), previewData?.filtered_rows || 0)} of{' '}
                  {(previewData?.filtered_rows || 0).toLocaleString()} rows
                </span>
                <span style={{ fontSize: '0.78rem', color: 'var(--ink-muted)', fontWeight: 500 }}>
                  Raw uploaded data only — not model predictions.
                </span>
              </div>
              <div className="chip-row">
                <button
                  type="button"
                  className="btn-pill btn-cream-outline"
                  disabled={previewLoading || previewOffset === 0}
                  onClick={() => loadDatasetPreview(Math.max(0, previewOffset - 50), previewQuery)}
                >
                  Previous 50
                </button>
                <button
                  type="button"
                  className="btn-pill btn-cream-outline"
                  disabled={
                    previewLoading ||
                    previewOffset + (previewData?.limit || 50) >= (previewData?.filtered_rows || 0)
                  }
                  onClick={() => loadDatasetPreview(previewOffset + 50, previewQuery)}
                >
                  Next 50
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Separate Popup Modal for Highest-Risk Customers */}
      {showHighRiskModal && dataset?.preview_rows?.length > 0 && (
        <div
          className="modal-backdrop"
          onClick={() => setShowHighRiskModal(false)}
        >
          <div
            className="modal-glass"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <div>
                <h2 className="cream-card-title" style={{ fontSize: '1.2rem' }}>
                  Highest-Risk Customers in Active Dataset
                </h2>
                <p className="cream-card-sub">
                  Click any Customer ID row below to inspect their full risk profile · Avg Risk:{' '}
                  {dataset.avg_risk_percent}%
                </p>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setShowHighRiskModal(false)}
                aria-label="Close popup"
              >
                <X size={18} />
              </button>
            </div>

            <div className="table-scroll" style={{ marginTop: 0, overflowY: 'auto' }}>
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
                      onClick={() => {
                        setShowHighRiskModal(false)
                        screenCustomer(row.customer_id)
                      }}
                    >
                      <td className="mono">{row.customer_id}</td>
                      <td>{row.risk_percent}%</td>
                      <td>
                        <span
                          className={`status-chip ${
                            row.tier_key || (row.decision === 'Good' ? 'low' : row.decision === 'Manual Review' ? 'medium' : 'high')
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
          </div>
        </div>
      )}

      {/* Separate Popup Modal for All Customer Features */}
      {showAllModal && prediction && (
        <div
          className="modal-backdrop"
          onClick={() => setShowAllModal(false)}
        >
          <div
            className="modal-glass"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <div>
                <h2 className="cream-card-title" style={{ fontSize: '1.2rem' }}>
                  All Dataset Information — Customer{' '}
                  <span className="mono">#{prediction.customer_id}</span>
                </h2>
                <p className="cream-card-sub">
                  Showing all {prediction.all_features?.length || 0} available features from{' '}
                  {prediction.found_in}
                </p>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => setShowAllModal(false)}
                aria-label="Close popup"
              >
                <X size={18} />
              </button>
            </div>

            <div className="modal-controls">
              <div className="search-pill-form" style={{ padding: '8px 16px', background: '#ffffff' }}>
                <Search size={16} color="#64748b" />
                <input
                  type="text"
                  className="search-pill-input"
                  placeholder="Filter by readable name, raw column, or value (e.g. Score, Late, Visa)..."
                  value={featureQuery}
                  onChange={(e) => setFeatureQuery(e.target.value)}
                />
              </div>

              <div className="modal-tabs">
                {['All', ...Array.from(new Set((prediction.all_features || []).map((f) => f.category || 'Other')))].map(
                  (cat) => {
                    const count =
                      cat === 'All'
                        ? (prediction.all_features || []).length
                        : (prediction.all_features || []).filter((f) => (f.category || 'Other') === cat).length
                    return (
                      <button
                        key={cat}
                        type="button"
                        className={`modal-tab-pill ${activeCategory === cat ? 'active' : ''}`}
                        onClick={() => setActiveCategory(cat)}
                      >
                        {cat} ({count})
                      </button>
                    )
                  }
                )}
              </div>
            </div>

            <div className="modal-body-scroll">
              {(prediction.all_features || [])
                .filter((item) => {
                  if (activeCategory !== 'All' && (item.category || 'Other') !== activeCategory) {
                    return false
                  }
                  const q = featureQuery.trim().toLowerCase()
                  if (!q) return true
                  return (
                    item.feature.toLowerCase().includes(q) ||
                    item.label.toLowerCase().includes(q) ||
                    item.value.toLowerCase().includes(q) ||
                    (item.category || '').toLowerCase().includes(q)
                  )
                })
                .map((item) => {
                  const isMuted = item.value === '0' || item.value === '$0' || item.value === '—' || item.value === 'No (0)'
                  return (
                    <div
                      key={item.feature}
                      className={`modal-feature-row ${!isMuted ? 'highlight' : ''}`}
                    >
                      <div className="modal-feature-left">
                        <div className="modal-feature-label">{item.label}</div>
                        <div className="modal-feature-meta">
                          <span className="modal-cat-tag">{item.category || 'Other'}</span>
                          <span className="modal-feature-code mono">{item.feature}</span>
                        </div>
                      </div>
                      <div className={`modal-feature-value ${isMuted ? 'muted' : ''}`}>
                        {item.value}
                      </div>
                    </div>
                  )
                })}
            </div>
          </div>
        </div>
      )}
      </div>
    </>
  )
}
