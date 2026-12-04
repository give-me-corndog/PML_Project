import type { ReactNode } from 'react'
import type { Label } from '../lib/api'
import { pct } from '../lib/constants'
import { featureHelp, featureLabel } from '../lib/features'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui-kit/select'

/** Horizontal risk bar with a tick at the 50% decision threshold. */
export function Meter({ p, size = 'md' }: { p: number; size?: 'sm' | 'md' | 'lg' }) {
  return (
    <span className={`meter meter-${size} ${p >= 0.5 ? 'meter-risk' : 'meter-safe'}`} role="img" aria-label={`Dropout risk ${pct(p)}`}>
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

/** Small "i" button that shows `text` on hover or keyboard focus. */
export function InfoTip({ text, about }: { text: string; about: string }) {
  return (
    <span className="infotip">
      <button type="button" aria-label={`About ${about}`}>i</button>
      <span role="tooltip">{text}</span>
    </span>
  )
}

/** A feature's display name plus its explanation tooltip. */
export function FeatureName({ name }: { name: string }) {
  const label = featureLabel(name)
  const help = featureHelp(name)
  return <span className="feature-name">{label}{help && <InfoTip text={help} about={label} />}</span>
}

/** Form label for a feature field: the label itself stays clickable, the tooltip sits beside it. */
export function FieldLabel({ name, htmlFor }: { name: string; htmlFor: string }) {
  const label = featureLabel(name)
  const help = featureHelp(name)
  return (
    <div className="field-label">
      <label htmlFor={htmlFor}>{label}</label>
      {help && <InfoTip text={help} about={label} />}
    </div>
  )
}

/** shadcn Select for a list of string-valued options (drop-in for a native <select>). */
export function OptionSelect({ id, value, onChange, options, label, className }: {
  id?: string
  value: string
  onChange: (v: string) => void
  options: { value: string; label: string }[]
  label?: string
  className?: string
}) {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger id={id} aria-label={label} className={className}><SelectValue /></SelectTrigger>
      <SelectContent>
        {options.map(o => <SelectItem key={o.value} value={o.value}>{o.label}</SelectItem>)}
      </SelectContent>
    </Select>
  )
}
