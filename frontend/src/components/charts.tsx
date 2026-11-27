import { useState } from 'react'
import {
  Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import type { ModelId } from '../lib/api'
import { SERIES_COLOR, SERIES_SHAPE, modelName, pct } from '../lib/constants'

const AXIS = { fill: 'var(--muted-foreground)', fontSize: 12, fontFamily: 'var(--font-sans)' }

/** A model's marker (also used in legends), centred on cx/cy. */
export function ModelMark({ model, cx = 6, cy = 6, r = 4.5, stroke = 'var(--card)' }: {
  model: ModelId; cx?: number; cy?: number; r?: number; stroke?: string
}) {
  const fill = SERIES_COLOR[model]
  switch (SERIES_SHAPE[model]) {
    case 'square': return <rect x={cx - r} y={cy - r} width={r * 2} height={r * 2} rx={1.5} fill={fill} stroke={stroke} strokeWidth={2} />
    case 'diamond': return <path d={`M${cx} ${cy - r * 1.3}L${cx + r * 1.3} ${cy}L${cx} ${cy + r * 1.3}L${cx - r * 1.3} ${cy}Z`} fill={fill} stroke={stroke} strokeWidth={2} />
    case 'triangle': return <path d={`M${cx} ${cy - r * 1.3}L${cx + r * 1.25} ${cy + r}L${cx - r * 1.25} ${cy + r}Z`} fill={fill} stroke={stroke} strokeWidth={2} strokeLinejoin="round" />
    case 'ring': return <circle cx={cx} cy={cy} r={r - 0.5} fill="var(--card)" stroke={fill} strokeWidth={2.5} />
    default: return <circle cx={cx} cy={cy} r={r} fill={fill} stroke={stroke} strokeWidth={2} />
  }
}

export function ModelLegend({ models, highlight }: { models: ModelId[]; highlight?: ModelId }) {
  return (
    <ul className="legend" aria-label="Models">
      {models.map(m => (
        <li key={m} className={m === highlight ? 'legend-current' : ''}>
          <svg width="14" height="14" viewBox="0 0 12 12" aria-hidden="true" overflow="visible"><ModelMark model={m} r={4} stroke="none" /></svg>
          {modelName(m)}{m === highlight && ' (selected)'}
        </li>
      ))}
    </ul>
  )
}

interface DotProps { cx?: number; cy?: number; value?: number | null }

/** Lines across the three stages, one per model. The y-axis is zoomed to the data (lines, not bars, so no zero baseline). */
export function MetricLineChart({ data, models, highlight, label }: {
  data: Record<string, string | number | null>[]
  models: ModelId[]
  highlight: ModelId
  label: string
}) {
  const [hoverModel, setHoverModel] = useState<ModelId | null>(null)
  const vals = data.flatMap(d => models.map(m => d[m])).filter((v): v is number => typeof v === 'number')
  const lo = Math.max(0, Math.floor((Math.min(...vals) - 0.02) * 20) / 20)
  const hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.01) * 20) / 20)
  const ticks: number[] = []
  for (let t = lo; t <= hi + 1e-9; t += 0.05) ticks.push(+t.toFixed(2))

  return (
    <div role="img" aria-label={`${label} for each model across the three semesters. The same numbers are in the tables below.`}>
      <ModelLegend models={models} highlight={highlight} />
      <ResponsiveContainer width="100%" height={290}>
        <LineChart data={data} margin={{ top: 10, right: 24, bottom: 4, left: 0 }} onMouseLeave={() => setHoverModel(null)}>
          <CartesianGrid vertical={false} stroke="var(--border)" strokeDasharray="3 4" />
          <XAxis dataKey="stage" tick={AXIS} tickLine={false} axisLine={{ stroke: 'var(--border)' }} padding={{ left: 28, right: 28 }} />
          <YAxis domain={[lo, hi]} ticks={ticks} tick={AXIS} tickLine={false} axisLine={false} width={44} tickFormatter={v => Number(v).toFixed(2)} />
          <Tooltip
            cursor={{ stroke: 'var(--muted-foreground)', strokeDasharray: '3 3' }}
            content={({ active, payload, label: stage }) => {
              if (!active || !payload?.length) return null
              const rows = payload.filter(p => typeof p.value === 'number').sort((a, b) => Number(b.value) - Number(a.value))
              return (
                <div className="chart-tooltip">
                  <strong>{stage}</strong>
                  {rows.map(p => {
                    const m = p.dataKey as ModelId
                    return (
                      <div key={m} className={`flex items-center gap-2 ${m === highlight ? 'font-semibold text-foreground' : ''}`}>
                        <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true" overflow="visible"><ModelMark model={m} r={4} stroke="none" /></svg>
                        <span className="flex-1">{modelName(m)}</span>
                        <span className="tabular-nums">{Number(p.value).toFixed(3)}</span>
                      </div>
                    )
                  })}
                </div>
              )
            }}
          />
          {models.map(m => {
            const dim = hoverModel !== null && hoverModel !== m
            return (
              <Line
                key={m}
                type="linear"
                dataKey={m}
                name={modelName(m)}
                stroke={SERIES_COLOR[m]}
                strokeWidth={m === highlight ? 3 : 2}
                strokeDasharray={m === 'ensemble' ? '6 4' : undefined}
                strokeOpacity={dim ? 0.3 : 1}
                connectNulls
                isAnimationActive={false}
                onMouseEnter={() => setHoverModel(m)}
                dot={(p: DotProps) => p.value == null || p.cx == null || p.cy == null
                  ? <g key={`${m}-${p.cx}`} />
                  : <g key={`${m}-${p.cx}`} opacity={dim ? 0.3 : 1}><ModelMark model={m} cx={p.cx} cy={p.cy} r={m === highlight ? 5.5 : 4.5} /></g>}
                activeDot={(p: DotProps) => p.cx == null || p.cy == null ? <g /> : <ModelMark model={m} cx={p.cx} cy={p.cy} r={6.5} />}
              />
            )
          })}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

/** Distribution of predicted risk in 10-point bins; bins at or above the 50% threshold are flagged. */
export function RiskHistogram({ risks }: { risks: number[] }) {
  const bins = Array.from({ length: 10 }, (_, i) => ({ lo: i / 10, label: `${i * 10}–${i * 10 + 10}%`, n: 0, flagged: 0, notFlagged: 0 }))
  for (const p of risks) bins[Math.min(9, Math.floor(p * 10))].n++
  for (const b of bins) { if (b.lo >= 0.5) b.flagged = b.n; else b.notFlagged = b.n }
  return (
    <div role="img" aria-label="Number of students in each 10-point band of predicted dropout risk">
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={bins} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barCategoryGap={2}>
          <CartesianGrid vertical={false} stroke="var(--border)" strokeDasharray="3 4" />
          <XAxis dataKey="label" tick={{ ...AXIS, fontSize: 11 }} tickLine={false} axisLine={{ stroke: 'var(--border)' }} interval={0} />
          <YAxis tick={AXIS} tickLine={false} axisLine={false} width={44} allowDecimals={false} />
          <ReferenceLine x="50–60%" stroke="var(--foreground)" strokeOpacity={0.5} strokeDasharray="4 3" position="start"
            label={{ value: 'flagged →', position: 'insideTopLeft', fill: 'var(--muted-foreground)', fontSize: 11 }} />
          <Tooltip
            cursor={{ fill: 'var(--muted)', opacity: 0.6 }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null
              const b = payload[0].payload as (typeof bins)[number]
              return (
                <div className="chart-tooltip">
                  <strong>Risk {b.label}</strong>
                  {b.n} student{b.n === 1 ? '' : 's'} ({risks.length ? pct(b.n / risks.length) : '0%'})
                  <div>{b.lo >= 0.5 ? 'Flagged as likely to drop out' : 'Not flagged'}</div>
                </div>
              )
            }}
          />
          <Bar dataKey="notFlagged" stackId="risk" fill="var(--safe)" fillOpacity={0.85} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="flagged" stackId="risk" fill="var(--destructive)" fillOpacity={0.85} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
      <p className="hint">Red bars are flagged (risk of 50% or more), green bars are not.</p>
    </div>
  )
}
