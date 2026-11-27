import { useEffect, useMemo, useState } from 'react'
import { createApi, type Features, type ModelId, type StageId } from './lib/api'
import { MODELS } from './lib/constants'
import { readStored, writeStored } from './lib/useResource'
import { Sidebar } from './components/Sidebar'
import { CsvView } from './views/CsvView'
import { ManualView, type Prefill } from './views/ManualView'
import { StudentsView } from './views/StudentsView'
import { MetricsView } from './views/MetricsView'
import { Segmented } from './components/ui'

type Tab = 'csv' | 'manual' | 'students' | 'metrics'
const TABS: { id: Tab; label: string }[] = [
  { id: 'csv', label: 'Upload CSV' },
  { id: 'manual', label: 'Enter manually' },
  { id: 'students', label: 'Test-set students' },
  { id: 'metrics', label: 'Model comparison' },
]
type Theme = 'light' | 'dark' | 'system'
const THEMES: { value: Theme; label: string }[] = [{ value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' }, { value: 'system', label: 'System' }]
const DEFAULT_API = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

const tabFromHash = (): Tab => {
  const h = window.location.hash.slice(1)
  return TABS.some(t => t.id === h) ? (h as Tab) : 'csv'
}

export default function App() {
  const [base, setBase] = useState(() => readStored('api-base', DEFAULT_API))
  const [model, setModel] = useState<ModelId>(() => {
    const m = readStored('model', 'xgboost')
    return MODELS.some(x => x.id === m) ? (m as ModelId) : 'xgboost'
  })
  const [stage, setStage] = useState<StageId>(() => {
    const s = Number(readStored('stage', '3'))
    return s === 1 || s === 2 || s === 3 ? s : 3
  })
  const [tab, setTab] = useState<Tab>(tabFromHash)
  const [prefill, setPrefill] = useState<(Prefill & { n: number }) | null>(null)

  const api = useMemo(() => createApi(base), [base])

  const [theme, setThemeState] = useState<Theme>(() => {
    const t = readStored('theme', 'system')
    return t === 'light' || t === 'dark' ? t : 'system'
  })
  const setTheme = (t: Theme) => { setThemeState(t); writeStored('theme', t) }
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const apply = () => document.documentElement.classList.toggle('dark', theme === 'dark' || (theme === 'system' && mq.matches))
    apply()
    mq.addEventListener('change', apply)
    return () => mq.removeEventListener('change', apply)
  }, [theme])

  useEffect(() => {
    const onHash = () => setTab(tabFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const go = (t: Tab) => { if (window.location.hash !== `#${t}`) history.pushState(null, '', `#${t}`); setTab(t) }
  const explain = (features: Features, source: string) => {
    setPrefill(p => ({ features, source, n: (p?.n ?? 0) + 1 }))
    go('manual')
    window.scrollTo({ top: 0 })
  }

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <span className="eyebrow">From-scratch boosting &amp; forests</span>
          <h1>Student dropout risk</h1>
          <p>
            Pick a model and the student's semester, then score a whole CSV, enter one student, browse the test set, or compare the models.
            Risk is the model's estimated chance that the student drops out; 50% or higher is flagged.
          </p>
        </div>
        <Segmented label="Colour theme" value={theme} options={THEMES} onChange={setTheme} />
      </header>

      <Sidebar
        api={api} model={model} stage={stage}
        onModel={m => { setModel(m); writeStored('model', m) }}
        onStage={s => { setStage(s); writeStored('stage', String(s)) }}
        onApiBase={b => { setBase(b); writeStored('api-base', b) }}
      />

      <main className="panel">
        <nav className="tabs" role="tablist" aria-label="Views">
          {TABS.map(t => (
            <button key={t.id} type="button" role="tab" id={`tab-${t.id}`} aria-selected={tab === t.id} aria-controls={`panel-${t.id}`} onClick={() => go(t.id)}>
              {t.label}
            </button>
          ))}
        </nav>
        {/* views stay mounted so an uploaded CSV or a filled form survives switching tabs */}
        <div role="tabpanel" id="panel-csv" aria-labelledby="tab-csv" hidden={tab !== 'csv'}>
          <CsvView api={api} model={model} stage={stage} onExplain={explain} />
        </div>
        <div role="tabpanel" id="panel-manual" aria-labelledby="tab-manual" hidden={tab !== 'manual'}>
          <ManualView key={prefill?.n ?? 0} api={api} model={model} stage={stage} prefill={prefill} onClearPrefill={() => setPrefill(null)} />
        </div>
        <div role="tabpanel" id="panel-students" aria-labelledby="tab-students" hidden={tab !== 'students'}>
          <StudentsView api={api} model={model} stage={stage} onExplain={explain} />
        </div>
        <div role="tabpanel" id="panel-metrics" aria-labelledby="tab-metrics" hidden={tab !== 'metrics'}>
          {tab === 'metrics' && <MetricsView api={api} model={model} stage={stage} />}
        </div>
      </main>
    </div>
  )
}
