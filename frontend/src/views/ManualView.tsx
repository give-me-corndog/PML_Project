import { useEffect, useEffectEvent, useMemo, useState } from 'react'
import type { Api, Feature, Features, ModelId, PredictResponse, StageId, WhatIfResponse } from '../lib/api'
import { BASE_MODELS, RESET_EXPLAINED, modelName, pct, stageName } from '../lib/constants'
import { useResource } from '../lib/useResource'
import { FeatureName, FieldLabel, LabelTag, Loading, Meter, Notice, OptionSelect } from '../components/ui'
import { WhatIfPanel } from './WhatIfPanel'

export interface Prefill { features: Features; source: string }

interface Props {
  api: Api
  model: ModelId
  stage: StageId
  prefill: Prefill | null
  onClearPrefill: () => void
}

interface Result {
  stage: StageId
  model: ModelId
  features: Features
  pred: PredictResponse
  whatif: WhatIfResponse | null
  whatifError: string | null
}

const GROUPS: [string, (n: string) => boolean][] = [
  ['1st-semester results', n => n.includes('1st sem')],
  ['2nd-semester results', n => n.includes('2nd sem')],
  ['Finances', n => /Tuition|Debtor|Scholarship/.test(n)],
  ['Family background', n => /^(Mother|Father)'s/.test(n)],
  ['Economy at enrolment', n => /Unemployment|Inflation|GDP/.test(n)],
  ['Application and course', n => /Application|Course|Daytime|Previous qualification|Admission/.test(n)],
  ['Personal', () => true],
]
const ORDER = ['Personal', 'Application and course', 'Family background', 'Finances', 'Economy at enrolment', '1st-semester results', '2nd-semester results']

function groupFeatures(features: Feature[]) {
  const out = new Map<string, Feature[]>(ORDER.map(g => [g, []]))
  for (const f of features) out.get(GROUPS.find(([, test]) => test(f.name))![0])!.push(f)
  return ORDER.map(g => [g, out.get(g)!] as const).filter(([, fs]) => fs.length)
}

const fieldId = (name: string) => 'f_' + name.replace(/\W+/g, '_')

export function ManualView({ api, model, stage, prefill, onClearPrefill }: Props) {
  const schema = useResource(`schema|${api.base}|${stage}`, () => api.schema(stage))
  // values the user typed (or a prefilled student); anything not here falls back to the schema default
  const [values, setValues] = useState<Record<string, string>>(() =>
    prefill ? Object.fromEntries(Object.entries(prefill.features).map(([k, v]) => [k, String(v)])) : {})
  const [result, setResult] = useState<Result | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showAll, setShowAll] = useState(false)

  const groups = useMemo(() => (schema.data ? groupFeatures(schema.data.features) : []), [schema.data])

  function currentFeatures(): Features {
    return Object.fromEntries((schema.data?.features ?? []).map(f => [f.name, Number(values[f.name] ?? f.default)]))
  }

  async function submit() {
    if (!schema.data) return
    const features = currentFeatures()
    setBusy(true); setError(null)
    try {
      const [pr, wr] = await Promise.allSettled([api.predict(stage, model, features), api.whatif(stage, model, features)])
      if (pr.status === 'rejected') throw pr.reason
      setResult({
        stage, model, features, pred: pr.value,
        whatif: wr.status === 'fulfilled' ? wr.value : null,
        whatifError: wr.status === 'rejected' ? (wr.reason as Error).message : null,
      })
      setShowAll(false)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e)); setResult(null)
    } finally {
      setBusy(false)
    }
  }

  // a student opened from another tab is scored as soon as the form is ready
  const autoRun = useEffectEvent(() => { if (prefill && !result && !busy) submit() })
  useEffect(() => {
    if (!schema.data) return
    let live = true
    queueMicrotask(() => { if (live) autoRun() })
    return () => { live = false }
  }, [schema.data])

  const stale = result && (result.stage !== stage || result.model !== model)

  return (
    <section aria-labelledby="man-h">
      <h2 id="man-h" className="sr-only">Enter manually</h2>
      {prefill && (
        <Notice>
          Loaded <strong>{prefill.source}</strong>. Edit any value and predict again.{' '}
          <button type="button" className="link" onClick={onClearPrefill}>Start from the typical student instead</button>
        </Notice>
      )}
      {schema.loading && <Loading what="fields" />}
      {schema.error && <Notice kind="error">{schema.error}</Notice>}
      {schema.data && (
        <form onSubmit={e => { e.preventDefault(); submit() }}>
          {groups.map(([group, fs]) => (
            <fieldset key={group} className="group">
              <legend>{group}</legend>
              <div className="grid-fields">
                {fs.map(f => {
                  const v = values[f.name] ?? String(f.default)
                  const set = (nv: string) => setValues(s => ({ ...s, [f.name]: nv }))
                  const changed = values[f.name] !== undefined && Number(values[f.name]) !== f.default
                  return (
                    <div className={`field ${changed ? 'changed' : ''}`} key={f.name}>
                      <FieldLabel name={f.name} htmlFor={fieldId(f.name)} />
                      {f.type === 'numeric' ? (
                        <>
                          <input id={fieldId(f.name)} type="number" required step={f.integer ? 1 : 'any'} value={v} onChange={e => set(e.target.value)} />
                          <small>Typical range {f.min}–{f.max}</small>
                        </>
                      ) : (
                        <OptionSelect id={fieldId(f.name)} value={v} onChange={set} options={[
                          ...(f.options?.some(o => String(o.value) === v) ? [] : [{ value: v, label: `Unknown code ${v}` }]),
                          ...(f.options ?? []).map(o => ({ value: String(o.value), label: f.type === 'categorical' ? `${o.label} (${o.value})` : o.label })),
                        ]} />
                      )}
                    </div>
                  )
                })}
              </div>
            </fieldset>
          ))}
          <div className="bar sticky-bar">
            <button type="submit" disabled={busy}>{busy ? 'Scoring…' : 'Predict'}</button>
            <button type="button" className="ghost" onClick={() => { setValues({}); setResult(null); setError(null); onClearPrefill() }}>
              Reset to typical student
            </button>
            <span className="hint">{Object.keys(values).length ? `${groups.flatMap(([, fs]) => fs).filter(f => values[f.name] !== undefined && Number(values[f.name]) !== f.default).length} values differ from the typical student` : 'Showing the typical student (training median or mode)'}</span>
          </div>
        </form>
      )}

      {error && <Notice kind="error">{error}</Notice>}

      {result && (
        <div className="results">
          {stale && (
            <Notice>
              This result is for {modelName(result.model)}, {stageName(result.stage)}.{' '}
              <button type="button" className="link" onClick={submit}>Predict with {modelName(model)}, {stageName(stage)}</button>
            </Notice>
          )}
          <h2>Result</h2>
          <div className="verdict mt">
            <LabelTag label={result.pred.label} long />
            <div className={`verdict-score ${result.pred.p_dropout >= 0.5 ? 'risk' : 'safe'}`}>
              <span className="big">{pct(result.pred.p_dropout)}</span>
              <span className="verdict-caption">dropout risk<small>{result.pred.p_dropout >= 0.5 ? 'at or above the 50% line, so flagged as a likely dropout' : 'below the 50% line, so not flagged as a dropout'}</small></span>
            </div>
          </div>
          <div className="mt"><Meter p={result.pred.p_dropout} size="lg" /></div>
          <div className="meter-scale" aria-hidden="true"><span>0% · low risk</span><span>50% line</span><span>high risk · 100%</span></div>
          <p className="hint">{modelName(result.model)}, {stageName(result.stage)}. Higher means more likely to drop out. Scores rank students by risk; they are not calibrated probabilities.</p>

          <Contributions result={result} showAll={showAll} onShowAll={() => setShowAll(true)} />

          <div className="mt">
            <h3>Dropout risk from every model</h3>
            {BASE_MODELS.map(m => {
              const p = m === result.model ? result.pred.p_dropout : result.pred.others[m]
              if (p == null) return null
              return (
                <div className={`cmp ${m === result.model ? 'cmp-current' : ''}`} key={m}>
                  <span>{modelName(m)}{m === result.model && <small> (selected)</small>}</span>
                  <Meter p={p} size="sm" />
                  <span className="num">{pct(p)}</span>
                </div>
              )
            })}
          </div>

          <div className="mt">
            <h3>Changes that would lower the risk</h3>
            {result.whatifError ? <Notice kind="error">What-if failed: {result.whatifError}</Notice>
              : result.whatif && result.whatif.changes.length ? (
                <ul className="plain">
                  {result.whatif.changes.filter((c, i, all) => all.findIndex(o => o.change === c.change) === i).map(c => (
                    <li key={c.change}>
                      {c.change}: {pct(c.p_before)} → <strong>{pct(c.p_after)}</strong>
                      {c.flips && <> <span className="tag tag-safe">flips to graduate</span></>}
                    </li>
                  ))}
                </ul>
              ) : <p className="hint">No single change we tested lowers this student's risk.</p>}
            <p className="hint">These are what the model associates with lower risk, not guaranteed outcomes.</p>
          </div>

          <WhatIfPanel key={`${result.stage}|${result.model}|${JSON.stringify(result.features)}`}
            api={api} schema={schema.data!} stage={result.stage} model={result.model} features={result.features} p={result.pred.p_dropout} />
        </div>
      )}
    </section>
  )
}

function Contributions({ result, showAll, onShowAll }: { result: Result; showAll: boolean; onShowAll: () => void }) {
  const all = result.pred.contributions ?? []
  const nonzero = all.filter(c => Math.abs(c.value) > 1e-9)
  const top = showAll ? nonzero : nonzero.slice(0, 10)
  const max = Math.max(...top.map(c => Math.abs(c.value)), 1e-9)
  const resetStyle = RESET_EXPLAINED.includes(result.model)

  return (
    <div className="mt">
      <h3>What drives this prediction</h3>
      {nonzero.length === 0 ? (
        <Notice>
          {resetStyle
            ? <>{modelName(result.model)} explains a prediction by resetting each feature to the typical student's value and measuring how the risk changes. This student matches the typical student on every feature that matters, so every contribution is zero. Change some values, or open a real student from the Test-set students tab, to see what drives the score.</>
            : <>No explanation was returned for this model.</>}
        </Notice>
      ) : (
        <>
          <p className="hint">
            Red pushes toward dropout, green toward graduating.{' '}
            {resetStyle ? 'Each bar is the change in risk if that feature were reset to the typical student\'s value.'
              : result.model === 'adaboost' ? 'Each bar is the weighted vote of the trees that split on that feature.'
                : 'Each bar is that feature\'s weighted linear evidence.'}{' '}
            Scales differ between models, so compare bars within one result only.
          </p>
          {top.map(c => (
            <div className="contrib" key={c.feature}>
              <span><FeatureName name={c.feature} /><small className="hint"> = {result.features[c.feature]}</small></span>
              <span className="track"><i className={c.value >= 0 ? 'pos' : 'neg'} style={{ width: `${(Math.abs(c.value) / max) * 50}%` }} /></span>
              <span className="num">{c.value > 0 ? '+' : ''}{c.value.toFixed(3)}</span>
            </div>
          ))}
          {!showAll && nonzero.length > top.length && (
            <button type="button" className="link" onClick={onShowAll}>Show all {nonzero.length} features</button>
          )}
        </>
      )}
    </div>
  )
}
