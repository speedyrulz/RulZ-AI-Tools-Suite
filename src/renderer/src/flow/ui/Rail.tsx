// The frame's left rail: the brand, the places, what runs now, this PC's meters, then search, help, theme and settings.
// 256 px wide; the same elements are 72 px wide (icons only) from 700 to 1239 px, and a top bar with a bottom bar on a
// phone: flow.css lays one set of elements out for each width. Ported from RulZ AI Trainer's Rail.tsx, with no Trainer data.
import type { ReactNode } from 'react'
import * as I from './icons'
import { Ring } from './parts'

export interface PlaceModel {
  id: string
  label: string
  href: string
  icon: ReactNode
  /** A count shown on the place, such as the runs that wait for you. */
  badge?: { count: number; label: string }
}

export interface RunCardModel {
  href: string
  /** The dot and the colour: running (green), attention (amber), neutral. */
  dot: 'running' | 'failed' | 'neutral'
  stateLabel: string
  name: string
  /** "Step 4 of 8" and "132 of 240". */
  lines: string[]
  /** The ring: a fraction, a turning quarter while there is no number, or none. */
  bar: number | 'busy' | null
  ringLabel: string
}

export interface MeterModel {
  gpus: { key: string; label: string; vram: string; frac: number; tip: string }[]
  disk: string | null
}

export function RunCard({ m }: { m: RunCardModel }): React.JSX.Element {
  const kind = m.dot === 'running' ? 'running' : m.dot === 'failed' ? 'failed' : 'neutral'
  return (
    <a href={m.href} className={`rz-runcard${m.bar === null ? ' rz-runcard--noring' : ''}`} aria-label={`${m.stateLabel}: ${m.name}. ${m.lines.join('. ')}`}>
      {m.bar !== null && <Ring bar={m.bar} kind={kind} label={m.ringLabel} />}
      <span className="rz-runcard__text">
        <span className={`rz-runcard__state rz-runcard__state--${m.dot}`}>
          <span className={`rz-dot${m.dot === 'running' ? ' rz-dot--pulse' : ''}`} aria-hidden />
          <span className="rz-runcard__word">{m.stateLabel}</span>
        </span>
        <b className="rz-runcard__name">{m.name}</b>
        {m.lines.map((l) => <span key={l} className="rz-tnum rz-runcard__line">{l}</span>)}
      </span>
    </a>
  )
}

export function Meters({ m }: { m: MeterModel }): React.JSX.Element | null {
  if (m.gpus.length === 0 && m.disk === null) return null
  return (
    <section className="rz-meters" aria-label="This PC">
      {m.gpus.map((g) => (
        <div className="rz-meter" key={g.key} title={g.tip}>
          <span className="rz-meter__row"><span>{g.label}</span></span>
          <span className="rz-meter__row"><span>VRAM</span><b className="rz-tnum">{g.vram}</b></span>
          <span className="rz-meter__bar" aria-hidden><i style={{ width: `${Math.round(Math.min(1, Math.max(0, g.frac)) * 100)}%` }} /></span>
        </div>
      ))}
      {m.disk !== null && (
        <div className="rz-meter rz-disk">
          <span className="rz-meter__row">
            <span className="rz-disk__name"><I.HardDrive className="rz-icon rz-disk__icon" aria-hidden /><span className="rz-disk__label">Disk</span></span>
            <b className="rz-tnum">{m.disk}</b>
          </span>
        </div>
      )}
    </section>
  )
}

export interface RailProps {
  theme: 'dark' | 'light'
  logo: { dark: string; light: string }
  brandLabel: string
  places: PlaceModel[]
  current: string | null
  runCard: RunCardModel
  meters: MeterModel
  helpOpen: boolean
  onSearch: () => void
  onHelp: () => void
  onTheme: () => void
  onSettings: () => void
}

export function Rail(p: RailProps): React.JSX.Element {
  return (
    <>
      <header className="fl-side">
        <div className="rz-rail">
          <a className="rz-brand" href={p.places[0]?.href ?? '#/'} aria-label={`${p.brandLabel}, home`}>
            <img src={p.theme === 'light' ? p.logo.light : p.logo.dark} alt="" />
            <span className="rz-brand__label" aria-hidden>{p.brandLabel}</span>
          </a>
          <nav className="rz-tabs" aria-label="Places">
            {p.places.map((x) => (
              <a key={x.id} className="rz-tab" href={x.href} title={x.label} aria-current={x.id === p.current ? 'page' : undefined}>
                {x.icon}
                <span className="rz-tab__label">{x.label}</span>
                {x.badge && x.badge.count > 0 && <span className="rz-badge rz-tab__q rz-tnum" aria-label={x.badge.label}>{x.badge.count}</span>}
              </a>
            ))}
          </nav>
          <div className="rz-rail__mid">
            <RunCard m={p.runCard} />
            <Meters m={p.meters} />
          </div>
          <div className="rz-search">
            <I.Search className="rz-icon" aria-hidden />
            <input readOnly value="" placeholder="Search" aria-label="Search (Ctrl+K)" aria-haspopup="dialog" onClick={p.onSearch}
              onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); p.onSearch() } }} />
            <span className="rz-kbd" aria-hidden>Ctrl K</span>
          </div>
          <div className="rz-rail__foot">
            <button type="button" className="rz-iconbtn fl-phone-only" aria-label="Search" onClick={p.onSearch}><I.Search className="rz-icon" aria-hidden /></button>
            <button type="button" className="rz-iconbtn rz-help" aria-label="Help" aria-expanded={p.helpOpen} aria-haspopup="dialog" title="Help" onClick={p.onHelp}>
              <I.Help className="rz-icon" aria-hidden />
              <span className="rz-help__word" aria-hidden>Help</span>
            </button>
            <button type="button" className="rz-iconbtn" aria-label={p.theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme'} title={p.theme === 'dark' ? 'Light theme' : 'Dark theme'} onClick={p.onTheme}>
              {p.theme === 'dark' ? <I.Sun className="rz-icon" aria-hidden /> : <I.Moon className="rz-icon" aria-hidden />}
            </button>
            <button type="button" className="rz-iconbtn" aria-label="Settings" aria-haspopup="dialog" title="Settings" onClick={p.onSettings}><I.Settings className="rz-icon" aria-hidden /></button>
          </div>
        </div>
      </header>
      {/* a phone has the places along the bottom */}
      <nav className="fl-bottom" aria-label="Places (phone)">
        {p.places.map((x) => (
          <a key={x.id} href={x.href} aria-current={x.id === p.current ? 'page' : undefined}>
            {x.icon}
            <span>{x.label}</span>
          </a>
        ))}
      </nav>
    </>
  )
}
