import type { ReactNode } from 'react'
import type { Label } from '../lib/api'
import { pct } from '../lib/constants'

/** Horizontal risk bar with a tick at the 50% decision threshold. */
export function Meter({ p, size = 'md' }: { p: number; size?: 'sm' | 'md' | 'lg' }) {
  return (
    <span className={`meter meter-${size}`} role="img" aria-label={`Risk ${pct(p)}`}>
      <i style={{ width: `${Math.max(0, Math.min(1, p)) * 100}%` }} />
      <b />
    </span>
  )
}

export function LabelTag({ label, long = false }: { label: Label | null; long?: boolean }) {
  if (!label) return <span className="hint">–</span>
  const d = label === 'Dropout'
  return <span className={`tag ${d ? 'tag-risk' : 'tag-safe'}`}>{long ? (d ? 'Likely to drop out' : 'Likely to graduate') : label}</span>
}

export function Notice({ kind = 'info', children }: { kind?: 'info' | 'error' | 'ok'; children: ReactNode }) {
  return <div className={`notice notice-${kind}`} role={kind === 'error' ? 'alert' : undefined}>{children}</div>
}

export function Loading({ what }: { what: string }) {
  return <p className="hint" aria-live="polite">Loading {what}…</p>
}

export function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T
  options: { value: T; label: string }[]
  onChange: (v: T) => void
  label: string
}) {
  return (
    <div className="segmented" role="radiogroup" aria-label={label}>
      {options.map(o => (
        <button key={o.value} type="button" role="radio" aria-checked={o.value === value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}
