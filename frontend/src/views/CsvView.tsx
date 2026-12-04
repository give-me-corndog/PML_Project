import { useMemo, useState } from 'react'
import type { Api, BatchResult, Features, ModelId, StageId } from '../lib/api'
import { modelName, pct, stageName } from '../lib/constants'
import { downloadText, parseCsv, toCsv, type ParsedCsv } from '../lib/csv'
import { useResource } from '../lib/useResource'
import { LabelTag, Loading, Meter, Notice, OptionSelect } from '../components/ui'
import { RiskHistogram } from '../components/charts'

interface Props {
  api: Api
  model: ModelId
  stage: StageId
  onExplain: (features: Features, source: string) => void
}

interface Run { items: (BatchResult & { line: number })[]; stage: StageId; model: ModelId; csv: ParsedCsv }

const CHUNK = 500
const PAGE = 25

/** Collapse per-row validation messages into a few readable groups. */
function groupErrors(items: BatchResult[]) {
  const counts = new Map<string, number>()
  for (const x of items) {
    if (!x.error) continue
    for (const part of x.error.split(/; (?!expected)/)) {
      const code = part.match(/^["']?(.+?)["']?=(\S+) is not a known code/)
      const range = part.match(/^["']?(.+?)["']?=(\S+) is outside/)
      const key = code ? `${code[1]}: code ${code[2]} never appears in the training data`
        : range ? `${range[1]}: value ${range[2]} is outside the range seen in training`
          : part.replace(/; expected one of \[.*?\]/, '')
      counts.set(key, (counts.get(key) ?? 0) + 1)
    }
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1])
}

export function CsvView({ api, model, stage, onExplain }: Props) {
  const [csv, setCsv] = useState<ParsedCsv | null>(null)
  const [fileError, setFileError] = useState<string | null>(null)
  const [over, setOver] = useState(false)
  const [run, setRun] = useState<Run | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [runError, setRunError] = useState<string | null>(null)
  const [sort, setSort] = useState<'risk' | 'row'>('risk')
  const [flaggedOnly, setFlaggedOnly] = useState(false)
  const [page, setPage] = useState(0)

  const schema = useResource(`schema|${api.base}|${stage}`, () => api.schema(stage))
  const names = useMemo(() => schema.data?.features.map(f => f.name) ?? [], [schema.data])
  const missing = csv ? names.filter(n => !csv.headers.includes(n)) : []

  async function loadFile(file: File | undefined) {
    if (!file) return
    const rows = parseCsv(await file.text())
    setRun(null); setRunError(null); setPage(0)
    if (rows.length < 2) { setCsv(null); setFileError(`${file.name} needs a header row and at least one student row.`); return }
    setFileError(null)
    setCsv({ name: file.name, headers: rows[0].map(h => h.trim()), data: rows.slice(1) })
  }

  function rowFeatures(r: string[], src: ParsedCsv) {
    return Object.fromEntries(names.map(n => {
      const v = (r[src.headers.indexOf(n)] ?? '').trim()
      return [n, v === '' || Number.isNaN(Number(v)) ? null : Number(v)]
    })) as Record<string, number | null>
  }

  async function score() {
    if (!csv) return
    setRunError(null)
    try {
      const rows = csv.data.map(r => rowFeatures(r, csv))
      const items: Run['items'] = []
      for (let i = 0; i < rows.length; i += CHUNK) {
        setBusy(`Scoring ${Math.min(i + CHUNK, rows.length)} of ${rows.length}…`)
        const out = await api.predictBatch(stage, model, rows.slice(i, i + CHUNK))
        out.results.forEach(x => items.push({ ...x, line: i + x.row + 1 }))
      }
      setRun({ items, stage, model, csv }); setPage(0)
    } catch (e) {
      setRunError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(null)
    }
  }

  const current = run && run.stage === stage && run.model === model && run.csv === csv ? run : null
  const targetIdx = current ? current.csv.headers.indexOf('Target') : -1

  const view = useMemo(() => {
    if (!current) return null
    const ok = current.items.filter(x => x.p_dropout != null)
    const flagged = ok.filter(x => x.label === 'Dropout')
    let list = flaggedOnly ? flagged : current.items.slice()
    list = list.sort(sort === 'risk' ? (a, b) => (b.p_dropout ?? -1) - (a.p_dropout ?? -1) : (a, b) => a.line - b.line)
    let agree = 0, known = 0
    if (targetIdx >= 0) {
      for (const x of ok) {
        const t = current.csv.data[x.line - 1][targetIdx]?.trim()
        if (t === 'Dropout' || t === 'Graduate') { known++; if (t === x.label) agree++ }
      }
    }
    return { ok, flagged, list, errors: groupErrors(current.items), agree, known }
  }, [current, flaggedOnly, sort, targetIdx])

  function download() {
    if (!current) return
    const byLine = new Map(current.items.map(x => [x.line, x]))
    const rows = [[...current.csv.headers, 'p_dropout', 'predicted_label', 'error'],
      ...current.csv.data.map((r, i) => {
        const x = byLine.get(i + 1)
        return [...current.csv.headers.map((_, k) => r[k] ?? ''), x?.p_dropout ?? '', x?.label ?? '', x?.error ?? '']
      })]
    downloadText(current.csv.name.replace(/\.csv$/i, '') + `_${current.model}_predictions.csv`, toCsv(rows))
  }

  const pages = view ? Math.max(1, Math.ceil(view.list.length / PAGE)) : 1
  const shown = view ? view.list.slice(page * PAGE, page * PAGE + PAGE) : []

  return (
    <section aria-labelledby="csv-h">
      <h2 id="csv-h" className="sr-only">Upload CSV</h2>
      <label
        className={`drop ${over ? 'over' : ''}`}
        onDragOver={e => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={e => { e.preventDefault(); setOver(false); loadFile(e.dataTransfer.files[0]) }}
      >
        <input type="file" accept=".csv,text/csv" onChange={e => loadFile(e.target.files?.[0])} />
        <strong>{csv ? csv.name : 'Choose a CSV file or drop it here'}</strong>
        <span className="hint">Comma or semicolon separated, with the student dataset's column headings. A <code>Target</code> column, if present, is used to check the predictions.</span>
      </label>

      {fileError && <Notice kind="error">{fileError}</Notice>}
      {schema.error && <Notice kind="error">{schema.error}</Notice>}
      {csv && schema.loading && <Loading what="the column list" />}
      {csv && schema.data && (missing.length
        ? <Notice kind="error">
            Missing {missing.length} column{missing.length > 1 ? 's' : ''} needed for {stageName(stage)}:
            <ul className="plain">{missing.map(m => <li key={m}>{m}</li>)}</ul>
          </Notice>
        : <Notice kind="ok">{csv.data.length} students ready. {names.length} columns will be used; any others are ignored.</Notice>)}

      <div className="bar">
        <button type="button" onClick={score} disabled={!csv || !schema.data || missing.length > 0 || busy !== null}>
          Predict for all rows
        </button>
        <span className="hint" aria-live="polite">{busy}</span>
        {run && !current && !busy && <span className="hint">The model, semester or file changed since the last run. Predict again to update.</span>}
      </div>
      {runError && <Notice kind="error">{runError}</Notice>}

      {current && view && (
        <div className="results">
          <h2>{view.flagged.length} of {view.ok.length} students flagged as likely to drop out</h2>
          <p className="hint">{modelName(current.model)}, {stageName(current.stage)}. Flagged means a risk of 50% or higher.</p>

          <div className="stats">
            <div className="stat"><span className="stat-v">{view.ok.length ? pct(view.flagged.length / view.ok.length) : '–'}</span><span className="stat-l">flagged</span></div>
            <div className="stat"><span className="stat-v">{view.ok.length ? pct(view.ok.reduce((s, x) => s + (x.p_dropout ?? 0), 0) / view.ok.length) : '–'}</span><span className="stat-l">mean risk</span></div>
            {view.known > 0 && <div className="stat"><span className="stat-v">{pct(view.agree / view.known)}</span><span className="stat-l">match the Target column ({view.known} rows)</span></div>}
            {current.items.length > view.ok.length && <div className="stat stat-err"><span className="stat-v">{current.items.length - view.ok.length}</span><span className="stat-l">rows not scored</span></div>}
          </div>

          {view.ok.length > 0 && (
            <div className="panel inset">
              <h3>How risk is spread across the file</h3>
              <RiskHistogram risks={view.ok.map(x => x.p_dropout!)} />
            </div>
          )}

          {view.errors.length > 0 && (
            <Notice kind="error">
              <strong>Why some rows were not scored</strong>
              <ul className="plain">{view.errors.slice(0, 6).map(([msg, n]) => <li key={msg}>{msg} ({n} row{n > 1 ? 's' : ''})</li>)}</ul>
              {view.errors.length > 6 && <span>…and {view.errors.length - 6} more kinds of problem. The download lists every row's error.</span>}
              <p className="hint">The models only know the category codes and value ranges in the processed training data. Rows from the raw <code>data.csv</code> can contain codes that were never seen.</p>
            </Notice>
          )}

          <div className="bar">
            <label className="check"><input type="checkbox" checked={flaggedOnly} onChange={e => { setFlaggedOnly(e.target.checked); setPage(0) }} /> Show flagged only</label>
            <span className="inline-row">Sort by
              <OptionSelect label="Sort by" className="w-auto" value={sort} onChange={v => { setSort(v as 'risk' | 'row'); setPage(0) }}
                options={[{ value: 'risk', label: 'Highest risk' }, { value: 'row', label: 'CSV order' }]} />
            </span>
            <button type="button" className="ghost" onClick={download}>Download results as CSV</button>
          </div>

          <div className="scroll">
            <table>
              <thead><tr><th>Row</th><th>Risk</th><th>Prediction</th>{targetIdx >= 0 && <th>Target</th>}<th>Notes</th><th><span className="sr-only">Actions</span></th></tr></thead>
              <tbody>
                {shown.map(x => {
                  const raw = current.csv.data[x.line - 1]
                  const target = targetIdx >= 0 ? raw[targetIdx]?.trim() : ''
                  return (
                    <tr key={x.line}>
                      <td className="num-l">{x.line}</td>
                      <td>{x.p_dropout == null ? '–' : <span className="risk-cell"><Meter p={x.p_dropout} size="sm" />{pct(x.p_dropout)}</span>}</td>
                      <td><LabelTag label={x.label} /></td>
                      {targetIdx >= 0 && <td className={target && x.label && target !== x.label ? 'err' : ''}>{target || '–'}</td>}
                      <td className="err small-text">{x.error}</td>
                      <td>{x.p_dropout != null && (
                        <button type="button" className="link" onClick={() => onExplain(rowFeatures(raw, current.csv) as Features, `${current.csv.name}, row ${x.line}`)}>Explain</button>
                      )}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {pages > 1 && (
            <div className="pager">
              <button type="button" className="ghost small" disabled={page === 0} onClick={() => setPage(p => p - 1)}>Previous</button>
              <span className="hint">Page {page + 1} of {pages} · {view.list.length} rows</span>
              <button type="button" className="ghost small" disabled={page >= pages - 1} onClick={() => setPage(p => p + 1)}>Next</button>
            </div>
          )}
        </div>
      )}
    </section>
  )
}
