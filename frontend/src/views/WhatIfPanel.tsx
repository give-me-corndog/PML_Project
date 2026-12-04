import { useEffect, useState } from 'react'
import type { Api, BatchResult, Features, ModelId, StageId, StageSchema } from '../lib/api'
import { LEVERS, pct } from '../lib/constants'
import { FieldLabel, LabelTag, Meter, Notice, OptionSelect } from '../components/ui'

interface Props {
  api: Api
  schema: StageSchema
  stage: StageId
  model: ModelId
  features: Features
  p: number
}

/** Edit a few actionable features and re-score the student live (debounced, via /predict_batch). */
export function WhatIfPanel({ api, schema, stage, model, features, p }: Props) {
  const levers = LEVERS.map(n => schema.features.find(f => f.name === n)).filter(f => f !== undefined)
  const [draft, setDraft] = useState<Record<string, string>>({})
  const [out, setOut] = useState<{ key: string; result?: BatchResult; error?: string } | null>(null)

  const scenario: Features = { ...features }
  let changed = 0
  for (const [k, v] of Object.entries(draft)) {
    const n = Number(v)
    if (v !== '' && !Number.isNaN(n)) { scenario[k] = n; if (n !== features[k]) changed++ }
  }
  const key = JSON.stringify(scenario)

  useEffect(() => {
    if (!changed) return
    let live = true
    const t = setTimeout(() => {
      api.predictBatch(stage, model, [JSON.parse(key)]).then(
        res => { if (live) setOut({ key, result: res.results[0] }) },
        (e: unknown) => { if (live) setOut({ key, error: e instanceof Error ? e.message : String(e) }) },
      )
    }, 300)
    return () => { live = false; clearTimeout(t) }
  }, [api, stage, model, key, changed])

  const cur = out && out.key === key ? out : null
  const x = cur?.result

  return (
    <div className="mt whatif">
      <h3>Try your own what-if</h3>
      <p className="hint">Change any of these to see how this student's risk moves. Everything else stays as entered. If you raise approved units from 0, set that semester's grade too.</p>
      <div className="grid-fields mt">
        {levers.map(f => {
          const id = 'w_' + f.name.replace(/\W+/g, '_')
          const v = draft[f.name] ?? String(features[f.name])
          const set = (nv: string) => setDraft(d => ({ ...d, [f.name]: nv }))
          const entered = f.options?.find(o => o.value === features[f.name])?.label ?? features[f.name]
          const enrolled = f.name.endsWith('(approved)') ? features[f.name.replace('(approved)', '(enrolled)')] : undefined
          return (
            <div className={`field ${draft[f.name] !== undefined && Number(draft[f.name]) !== features[f.name] ? 'changed' : ''}`} key={f.name}>
              <FieldLabel name={f.name} htmlFor={id} />
              {f.type === 'numeric'
                ? <input id={id} type="number" min={0} max={enrolled} step={f.integer ? 1 : 'any'} value={v} onChange={e => set(e.target.value)} />
                : <OptionSelect id={id} value={v} onChange={set} options={(f.options ?? []).map(o => ({ value: String(o.value), label: o.label }))} />}
              <small>Entered: {entered}{enrolled !== undefined && ` · ${enrolled} enrolled`}</small>
            </div>
          )
        })}
      </div>
      {changed > 0 && <button type="button" className="link mt" onClick={() => setDraft({})}>Undo all changes</button>}

      <div className="mt" aria-live="polite">
        {!changed ? <p className="hint">Change a value above to see the effect.</p>
          : !cur ? <p className="hint">Scoring…</p>
            : cur.error ? <Notice kind="error">{cur.error}</Notice>
              : x?.error ? <Notice kind="error">{x.error}</Notice>
                : x && x.p_dropout != null && (() => {
                  const d = (x.p_dropout - p) * 100
                  const flips = x.label !== (p >= 0.5 ? 'Dropout' : 'Graduate')
                  return (
                    <>
                      <div className="cmp"><span>As entered</span><Meter p={p} size="sm" /><span className="num">{pct(p)}</span></div>
                      <div className="cmp cmp-current"><span>With changes</span><Meter p={x.p_dropout} size="sm" /><span className="num">{pct(x.p_dropout)}</span></div>
                      <p>
                        <strong>{Math.abs(d) < 0.05 ? 'Risk is unchanged.' : `Risk ${d < 0 ? 'falls' : 'rises'} by ${Math.abs(d).toFixed(1)} percentage points.`}</strong>{' '}
                        <LabelTag label={x.label} long />{flips && ' The prediction changes.'}
                      </p>
                      <p className="hint">{changed} value{changed > 1 ? 's' : ''} changed. This is the model's estimate, not a guaranteed outcome.</p>
                    </>
                  )
                })()}
      </div>
    </div>
  )
}
