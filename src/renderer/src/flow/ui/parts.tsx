// The guide's small parts as React components. Nothing here knows the launcher or a workflow: the native apps' web screens
// will use the same set.
import type { ReactNode } from 'react'
import * as I from './icons'

export type Tint = 'neutral' | 'blue' | 'amber' | 'orange' | 'violet' | 'teal' | 'pink'
export type Tone = 'neutral' | 'ok' | 'warn' | 'danger'

export const whole = (frac: number): number => Math.round(Math.min(1, Math.max(0, frac)) * 100)

/** SectionIcon: the tinted tile that names a section. */
export function TintTile({ tint = 'neutral', round, children }: { tint?: Tint; round?: boolean; children: ReactNode }): React.JSX.Element {
  return <span className={`rz-tint rz-tint--${tint}${round ? ' rz-tint--round' : ''}`}>{children}</span>
}

/** Badge. `dot` is the pulsing dot of a running thing. */
export function Badge({ tone = 'neutral', dot, icon, children }: { tone?: Tone; dot?: boolean; icon?: ReactNode; children: ReactNode }): React.JSX.Element {
  const cls = tone === 'neutral' ? '' : ` rz-badge--${tone}`
  return (
    <span className={`rz-badge${cls}`}>
      {dot && <span className="rz-dot" aria-hidden />}
      {icon}
      {children}
    </span>
  )
}

/** StatusLine: one sentence with an icon, and with `button` what can be done about it, on the right. `error` and `warn` are read out when they appear. */
export function StatusLine({ tone, children, action, icon, button }: { tone: 'ok' | 'warn' | 'error' | 'wait'; children: ReactNode; action?: ReactNode; icon?: 'cloud' | 'server' | null; button?: ReactNode }): React.JSX.Element {
  const Icon = icon === 'cloud' ? I.Cloud : icon === 'server' ? I.Server : tone === 'ok' ? I.Check : tone === 'wait' ? I.Info : I.Warn
  return (
    <div className={`rz-status rz-status--${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
      <Icon className="rz-icon" aria-hidden />
      <span className="fl-grow">{children}{action}</span>
      {button}
    </div>
  )
}

export function Switch({ checked, onChange, label, disabled }: { checked: boolean; onChange: (on: boolean) => void; label: string; disabled?: boolean }): React.JSX.Element {
  return <button type="button" role="switch" className="rz-switch" aria-checked={checked} aria-label={label} disabled={disabled} onClick={() => onChange(!checked)} />
}

/** A row with a title, a hint and a switch (the drawings' `fl-sw`). */
export function SwitchRow({ title, hint, checked, onChange }: { title: string; hint: string; checked: boolean; onChange: (on: boolean) => void }): React.JSX.Element {
  return (
    <div className="fl-sw">
      <span>
        <b className="fl-lab">{title}</b>
        <span className="fl-hint">{hint}</span>
      </span>
      <Switch checked={checked} onChange={onChange} label={title} />
    </div>
  )
}

export function Chip({ pressed, count, onClick, children }: { pressed: boolean; count?: number; onClick: () => void; children: ReactNode }): React.JSX.Element {
  return (
    <button type="button" className="rz-chip" aria-pressed={pressed} onClick={onClick}>
      {children}
      {count !== undefined && <span className="rz-chip__count">{count}</span>}
    </button>
  )
}

/** SegmentedControl. A choice may be disabled and say why (`note`). */
export function Seg<T extends string>({ label, value, options, onChange }: {
  label: string
  value: T
  options: readonly { value: T; label: string; disabled?: boolean; note?: string }[]
  onChange: (v: T) => void
}): React.JSX.Element {
  return (
    <div className="rz-seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" className="rz-seg__b" aria-pressed={value === o.value} disabled={o.disabled} aria-describedby={o.note} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

/** A labelled field: the label, the control, a hint under it. */
export function Field({ id, label, hint, error, children }: { id: string; label: string; hint?: ReactNode; error?: string | null; children: ReactNode }): React.JSX.Element {
  return (
    <div className="fl-f">
      <label htmlFor={id}>{label}</label>
      {children}
      {error ? <small className="fl-error" id={`${id}-h`}>{error}</small> : hint ? <small id={`${id}-h`}>{hint}</small> : null}
    </div>
  )
}

/** A number box with its unit inside it on the right. */
export function UnitInput({ id, value, unit, onChange, hintId, bad, disabled }: { id: string; value: string; unit: string; onChange: (v: string) => void; hintId?: string; bad?: boolean; disabled?: boolean }): React.JSX.Element {
  return (
    <span className="fl-unit">
      <input className="rz-input" id={id} value={value} inputMode="decimal" autoComplete="off" aria-describedby={hintId} aria-invalid={bad || undefined} disabled={disabled} onChange={(e) => onChange(e.target.value)} />
      <span aria-hidden>{unit}</span>
    </span>
  )
}

/** StatTile list. */
export function Stats({ items }: { items: { icon: ReactNode; tint: Tint; label: string; value: string; sub?: string; subOk?: boolean }[] }): React.JSX.Element {
  return (
    <dl className="rz-stats">
      {items.map((s) => (
        <div className="rz-stat" key={s.label}>
          <dt><TintTile tint={s.tint}>{s.icon}</TintTile>{s.label}</dt>
          <dd>{s.value}</dd>
          {s.sub && <dd className={`rz-stat__x${s.subOk ? ' rz-stat__x--ok' : ''}`}>{s.sub}</dd>}
        </div>
      ))}
    </dl>
  )
}

/** PageHeader. With `back`, a back button comes first (the run pages). */
export function PageHead({ title, hint, back, badge, actions }: { title: string; hint?: string; back?: { label: string; onClick: () => void }; badge?: ReactNode; actions?: ReactNode }): React.JSX.Element {
  return (
    <div className="rz-pagehead fl-pagehead">
      {back && (
        <button type="button" className="rz-iconbtn rz-pagehead__back" aria-label={back.label} onClick={back.onClick}>
          <I.ArrowLeft className="rz-icon" aria-hidden />
        </button>
      )}
      <div className="rz-pagehead__t">
        <h1>{title}</h1>
        {hint && <p>{hint}</p>}
      </div>
      {badge}
      {actions && <div className="fl-actions">{actions}</div>}
    </div>
  )
}

/** The small progress ring of the RunCard, the list rows and the run band. */
export function Ring({ bar, kind = 'running', label, size }: { bar: number | 'busy'; kind?: 'running' | 'finished' | 'failed' | 'neutral'; label: string; size?: 'lg' | 'sm' }): React.JSX.Element {
  const r = 26
  const c = 2 * Math.PI * r
  const busy = bar === 'busy'
  const frac = busy ? 0.25 : bar
  const cls = `rz-ring rz-ring--${kind}${size ? ` rz-ring--${size}` : ''}${busy ? ' rz-ring--busy' : ''}`
  return (
    <span className={cls} role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={busy ? undefined : whole(frac)}>
      <svg viewBox="0 0 60 60" aria-hidden>
        <circle className="rz-ring__track" cx="30" cy="30" r={r} />
        <circle className="rz-ring__fill" cx="30" cy="30" r={r} strokeDasharray={`${(frac * c).toFixed(2)} ${c.toFixed(2)}`} transform="rotate(-90 30 30)" />
      </svg>
      {!busy && size !== 'sm' && <b className="rz-ring__pct rz-tnum" aria-hidden>{whole(frac)}%</b>}
    </span>
  )
}

/** The panel card of the guide with an optional heading. */
export function PanelCard({ title, id, children }: { title?: string; id?: string; children: ReactNode }): React.JSX.Element {
  return (
    <section className="rz-panelcard" aria-labelledby={title ? id : undefined}>
      {title && <h2 className="rz-panelcard__h" id={id}>{title}</h2>}
      {children}
    </section>
  )
}

/** A dismissible toast for a failed action, or (`ok`) one that worked. */
export function Toasts({ list, onClose }: { list: { id: number; text: string; ok?: boolean }[]; onClose: (id: number) => void }): React.JSX.Element {
  return (
    <div className="fl-toasts" aria-live="polite">
      {list.map((t) => (
        <div className={t.ok ? 'rz-toast' : 'rz-toast rz-toast--error'} key={t.id}>
          {t.ok && <I.Check className="rz-icon" aria-hidden />}
          <span>{t.text}</span>
          <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Dismiss" onClick={() => onClose(t.id)}><I.X className="rz-icon" aria-hidden /></button>
        </div>
      ))}
    </div>
  )
}
