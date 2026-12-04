import { useState } from 'react'
import type { Api, Features, ModelId, StageId, StudentFilter } from '../lib/api'
import { BASE_MODELS, modelName, pct, stageName } from '../lib/constants'
import { useResource } from '../lib/useResource'
import { FeatureName, LabelTag, Loading, Meter, Notice, OptionSelect, Segmented } from '../components/ui'

interface Props {
  api: Api
  model: ModelId
  stage: StageId
  onExplain: (features: Features, source: string) => void
}

const PAGE = 25
const FILTERS: { value: StudentFilter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'misclassified', label: 'Misclassified' },
  { value: 'disagree', label: 'Models disagree' },
]

export function StudentsView({ api, model, stage, onExplain }: Props) {
  const [filter, setFilter] = useState<StudentFilter>('all')
  const [sort, setSort] = useState<'risk' | 'row'>('risk')
  const [page, setPage] = useState(0)
  const [selected, setSelected] = useState<number | null>(null)
  const [lookup, setLookup] = useState('')

  const q = { stage, model, filter, sort, limit: PAGE, offset: page * PAGE }
  const list = useResource(`students|${api.base}|${JSON.stringify(q)}`, () => api.students(q))
  const pages = list.data ? Math.max(1, Math.ceil(list.data.total / PAGE)) : 1

  const reset = (fn: () => void) => { fn(); setPage(0) }

  return (
    <section aria-labelledby="stu-h">
      <h2 id="stu-h">Test-set students</h2>
      <p className="hint">
        The {stageName(stage)} test split (20%, stratified, the same for every model). Each row has the true outcome next to {modelName(model)}'s prediction.
        Open a student to see their record and explain the prediction.
      </p>

      <div className="bar">
        <Segmented label="Filter" value={filter} options={FILTERS} onChange={v => reset(() => setFilter(v))} />
        <span className="inline-row">Sort by
          <OptionSelect label="Sort by" className="w-auto" value={sort} onChange={v => reset(() => setSort(v as 'risk' | 'row'))}
            options={[{ value: 'risk', label: 'Highest risk' }, { value: 'row', label: 'Dataset row' }]} />
        </span>
        <form className="inline-row" onSubmit={e => { e.preventDefault(); if (lookup.trim() !== '' && Number.isInteger(Number(lookup))) setSelected(Number(lookup)) }}>
          <label htmlFor="lookup" className="sr-only">Open dataset row</label>
          <input id="lookup" type="number" min={0} placeholder="Any row #" value={lookup} onChange={e => setLookup(e.target.value)} className="narrow" />
          <button type="submit" className="ghost small">Open</button>
        </form>
      </div>
      {filter === 'disagree' && <p className="hint">Students where the four base models do not all predict the same label.</p>}

      <div className={selected !== null ? 'split' : ''}>
      <div>
      {list.error && <Notice kind="error">{list.error}</Notice>}
      {list.loading && !list.data && <Loading what="students" />}
      {list.data && (
        <>
          <p className="hint">{list.data.total} student{list.data.total === 1 ? '' : 's'}{filter !== 'all' && ` (${FILTERS.find(f => f.value === filter)!.label.toLowerCase()})`}</p>
          <div className="scroll">
            <table className="clickable">
              <thead>
                <tr>
                  <th>Row</th><th>Actual</th><th>Predicted</th><th>Risk ({modelName(model)})</th>
                  <th className="num" title="How many of the four base models flag this student (risk of 50% or more)">Models flagging</th>
                </tr>
              </thead>
              <tbody>
                {list.data.items.map(s => (
                  <tr key={s.row} className={selected === s.row ? 'selected' : ''} onClick={() => setSelected(s.row)}>
                    <td className="num-l"><button type="button" className="link" onClick={e => { e.stopPropagation(); setSelected(s.row) }}>{s.row}</button></td>
                    <td><LabelTag label={s.y_true} /></td>
                    <td><LabelTag label={s.label} /> {!s.correct && <span className="err small-text" title="Prediction differs from the actual outcome">✗ wrong</span>}</td>
                    <td><span className="risk-cell"><Meter p={s.p_dropout} size="sm" />{pct(s.p_dropout)}</span></td>
                    <td className="num" title={BASE_MODELS.map(m => `${modelName(m)}: ${pct(s.p_by_model[m])}`).join('\n')}>
                      {(() => {
                        const n = BASE_MODELS.filter(m => s.p_by_model[m] >= 0.5).length
                        return <span className={n === 0 || n === 4 ? '' : 'font-semibold text-primary'}>{n}/4</span>
                      })()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {pages > 1 && (
            <div className="pager">
              <button type="button" className="ghost small" disabled={page === 0} onClick={() => setPage(p => p - 1)}>Previous</button>
              <span className="hint">Page {page + 1} of {pages}</span>
              <button type="button" className="ghost small" disabled={page >= pages - 1} onClick={() => setPage(p => p + 1)}>Next</button>
            </div>
          )}
        </>
      )}

      </div>
      {selected !== null && (
        <StudentDetail api={api} row={selected} stage={stage} model={model} onClose={() => setSelected(null)} onExplain={onExplain} />
      )}
      </div>
    </section>
  )
}

function StudentDetail({ api, row, stage, model, onClose, onExplain }: {
  api: Api; row: number; stage: StageId; model: ModelId; onClose: () => void
  onExplain: (features: Features, source: string) => void
}) {
  const detail = useResource(`student|${api.base}|${stage}|${row}`, () => api.student(row, stage))
  const schema = useResource(`schema|${api.base}|${stage}`, () => api.schema(stage))
  const d = detail.data

  const display = (name: string, v: number) => {
    const f = schema.data?.features.find(x => x.name === name)
    return f?.options?.find(o => o.value === v)?.label ?? String(v)
  }

  return (
    <div className="panel detail" aria-live="polite">
      <div className="row space">
        <h3>Student, row {row}</h3>
        <button type="button" className="ghost small" onClick={onClose}>Close</button>
      </div>
      {detail.loading && <Loading what="the student" />}
      {detail.error && <Notice kind="error">{detail.error}</Notice>}
      {d && (
        <>
          <p className="hint">
            {stageName(stage)}. Actual outcome: <LabelTag label={d.y_true} />.{' '}
            {d.in_test_set ? 'In the test set, so no model saw this student during training.' : <strong>In the training set: the models have seen this student, so these scores are optimistic.</strong>}
          </p>
          <div className="mt">
            {BASE_MODELS.map(m => (
              <div className={`cmp ${m === model ? 'cmp-current' : ''}`} key={m}>
                <span>{modelName(m)}</span><Meter p={d.p_by_model[m]} size="sm" /><span className="num">{pct(d.p_by_model[m])}</span>
              </div>
            ))}
          </div>
          <div className="bar">
            <button type="button" onClick={() => onExplain(d.features, `dataset row ${row}${d.in_test_set ? ' (test set)' : ' (training set)'}, actual outcome ${d.y_true}`)}>
              Explain &amp; try what-ifs
            </button>
          </div>
          <details>
            <summary>All {Object.keys(d.features).length} features</summary>
            <dl className="kv">
              {Object.entries(d.features).map(([k, v]) => (
                <div key={k}><dt><FeatureName name={k} /></dt><dd>{display(k, v)}</dd></div>
              ))}
            </dl>
          </details>
        </>
      )}
    </div>
  )
}
