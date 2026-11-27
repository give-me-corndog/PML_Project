import { useState } from 'react'
import type { Api, ModelId, ModelMetrics, StageId } from '../lib/api'
import { BASE_MODELS, SERIES_COLOR, STAGES, modelName, stageName } from '../lib/constants'
import { useResource } from '../lib/useResource'
import { Loading, Notice, Segmented } from '../components/ui'
import { MetricLineChart } from '../components/charts'

interface Props { api: Api; model: ModelId; stage: StageId }

type MetricKey = 'f1_dropout' | 'precision' | 'recall' | 'accuracy' | 'roc_auc' | 'cv_f1_mean'
const METRICS: { value: MetricKey; label: string; long: string }[] = [
  { value: 'f1_dropout', label: 'Test F1', long: 'F1 on the Dropout class, test split' },
  { value: 'cv_f1_mean', label: 'CV F1', long: 'Mean 5-fold cross-validated F1 on the training split' },
  { value: 'precision', label: 'Precision', long: 'Of the students flagged, the share who did drop out' },
  { value: 'recall', label: 'Recall', long: 'Of the students who dropped out, the share flagged' },
  { value: 'accuracy', label: 'Accuracy', long: 'Share of all test students classified correctly' },
  { value: 'roc_auc', label: 'ROC AUC', long: 'How well the risk score ranks dropouts above graduates' },
]
const ALL_MODELS: ModelId[] = [...BASE_MODELS, 'ensemble']
const fmt = (v: number | null | undefined) => (v == null ? '—' : v.toFixed(3))

export function MetricsView({ api, model, stage }: Props) {
  const res = useResource(`metrics|${api.base}`, api.metrics)
  const [metric, setMetric] = useState<MetricKey>('f1_dropout')

  if (res.loading) return <Loading what="benchmark results" />
  if (res.error) return <Notice kind="error">{res.error}</Notice>
  const m = res.data
  if (!m) return null

  const get = (s: StageId, id: ModelId) => m.stages[String(s)]?.[id]
  const meta = METRICS.find(x => x.value === metric)!

  return (
    <section aria-labelledby="met-h">
      <h2 id="met-h">Model comparison</h2>
      <p className="hint">
        Every model scored on the same stratified test split ({Math.round(m.meta.split.test_size * 100)}%, random_state {m.meta.split.random_state}) and
        the same {m.meta.cv.k}-fold CV (seed {m.meta.cv.seed}). Generated {new Date(m.meta.generated_at).toLocaleString()} by <code>python -m eval.run_bench</code>.
      </p>

      <div className="panel inset mt">
        <div className="row space">
          <h3>{meta.label} by semester</h3>
          <Segmented label="Metric" value={metric} options={METRICS.map(({ value, label }) => ({ value, label }))} onChange={setMetric} />
        </div>
        <p className="hint">{meta.long}. More semester data makes every model better.{metric === 'cv_f1_mean' && ' The ensemble has no CV score.'}</p>
        <MetricLineChart
          label={meta.label}
          highlight={model}
          models={ALL_MODELS.filter(id => STAGES.some(st => get(st.id, id)?.[metric] != null))}
          data={STAGES.map(st => ({ stage: st.name, ...Object.fromEntries(ALL_MODELS.map(id => [id, (get(st.id, id)?.[metric] as number | null | undefined) ?? null])) }))}
        />
      </div>

      {STAGES.map(st => {
        const rows = ALL_MODELS.map(id => [id, get(st.id, id)] as const).filter((r): r is readonly [ModelId, ModelMetrics] => r[1] !== undefined)
        const best = (k: keyof ModelMetrics) => Math.max(...rows.map(([, v]) => (v[k] as number | null) ?? -1))
        const cols: [keyof ModelMetrics, string][] = [['f1_dropout', 'Test F1'], ['precision', 'Precision'], ['recall', 'Recall'], ['accuracy', 'Accuracy'], ['roc_auc', 'ROC AUC']]
        return (
          <div className={`mt ${st.id === stage ? 'stage-current' : ''}`} key={st.id}>
            <h3>{st.name} <small className="hint">({m.meta.stages[String(st.id)]})</small></h3>
            <div className="scroll">
              <table>
                <thead>
                  <tr><th>Model</th><th className="num">CV F1 (mean ± std)</th>{cols.map(([, l]) => <th key={l} className="num">{l}</th>)}</tr>
                </thead>
                <tbody>
                  {rows.map(([id, v]) => (
                    <tr key={id} className={id === model ? 'selected' : ''}>
                      <td><span className="swatch" style={{ background: SERIES_COLOR[id] }} />{modelName(id)}</td>
                      <td className={`num ${v.cv_f1_mean != null && v.cv_f1_mean === best('cv_f1_mean') ? 'best' : ''}`}>
                        {v.cv_f1_mean == null ? '—' : `${fmt(v.cv_f1_mean)} ± ${fmt(v.cv_f1_std)}`}
                      </td>
                      {cols.map(([k]) => <td key={k} className={`num ${v[k] === best(k) ? 'best' : ''}`}>{fmt(v[k] as number)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )
      })}
      <p className="hint mt">Bold marks the best score in each column. Saved AdaBoost models were refit without categorical features, so their CV scores here are lower than in the notebook.</p>

      <div className="mt">
        <h3>Confusion matrices: {modelName(model)}</h3>
        <p className="hint">Rows are the actual outcome, columns the prediction. Pick another model in the sidebar to compare.</p>
        <div className="cm-row">
          {STAGES.map(st => {
            const v = get(st.id, model)
            return v ? <Confusion key={st.id} title={stageName(st.id)} cm={v.confusion_matrix} /> : null
          })}
        </div>
      </div>
    </section>
  )
}

function Confusion({ title, cm }: { title: string; cm: ModelMetrics['confusion_matrix'] }) {
  const total = cm.matrix.flat().reduce((a, b) => a + b, 0)
  const max = Math.max(...cm.matrix.flat())
  return (
    <figure className="cm">
      <figcaption>{title}</figcaption>
      <table>
        <thead><tr><th /><th scope="col">Pred. {cm.labels[0]}</th><th scope="col">Pred. {cm.labels[1]}</th></tr></thead>
        <tbody>
          {cm.matrix.map((r, i) => (
            <tr key={i}>
              <th scope="row">{cm.labels[i]}</th>
              {r.map((n, j) => (
                <td key={j} className={i === j ? 'cm-hit' : 'cm-miss'} style={{ ['--a' as string]: String(0.12 + 0.6 * (n / max)) }}
                  title={`${n} students (${((n / total) * 100).toFixed(1)}%): actual ${cm.labels[i]}, predicted ${cm.labels[j]}`}>
                  <strong>{n}</strong><small>{((n / total) * 100).toFixed(1)}%</small>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  )
}
