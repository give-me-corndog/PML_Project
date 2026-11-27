import { useState } from 'react'
import type { Api, ModelId, StageId } from '../lib/api'
import { MODELS, STAGES, modelPath } from '../lib/constants'
import { useResource } from '../lib/useResource'

interface Props {
  api: Api
  model: ModelId
  stage: StageId
  onModel: (m: ModelId) => void
  onStage: (s: StageId) => void
  onApiBase: (base: string) => void
}

export function Sidebar({ api, model, stage, onModel, onStage, onApiBase }: Props) {
  const [draft, setDraft] = useState(api.base)
  const [nonce, setNonce] = useState(0)
  const health = useResource(`health|${api.base}|${nonce}`, api.health)

  return (
    <aside className="sidebar">
      <section className="panel">
        <fieldset>
          <legend>Model</legend>
          {MODELS.map(m => (
            <label key={m.id} className="opt">
              <input type="radio" name="model" value={m.id} checked={m.id === model} onChange={() => onModel(m.id)} />
              <span>{m.name}<small>{m.note}</small></span>
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Student's semester</legend>
          {STAGES.map(s => (
            <label key={s.id} className="opt">
              <input type="radio" name="stage" value={s.id} checked={s.id === stage} onChange={() => onStage(s.id)} />
              <span>{s.name}<small>{s.note}</small></span>
            </label>
          ))}
        </fieldset>
        <div className="hint">Model used</div>
        <code className="path">{modelPath(model, stage)}</code>
      </section>

      <section className="panel">
        <form onSubmit={e => { e.preventDefault(); onApiBase(draft); setNonce(n => n + 1) }}>
          <label htmlFor="api-base" className="hint">API address</label>
          <div className="inline-row">
            <input id="api-base" type="text" value={draft} onChange={e => setDraft(e.target.value)} spellCheck={false} />
            <button type="submit" className="ghost small">Connect</button>
          </div>
        </form>
        <p className={`status ${health.error ? 'err' : health.data ? 'ok' : ''}`} aria-live="polite">
          {health.loading && 'Checking connection…'}
          {health.error}
          {health.data && <>Connected: {health.data.models_loaded} models loaded
            {!health.data.results_loaded && <> · benchmark results missing, run <code>python -m eval.run_bench</code></>}</>}
        </p>
      </section>
    </aside>
  )
}
