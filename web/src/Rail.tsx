// The frame around every page: a left rail on a desktop window (the brand, the five places, what is running, this
// machine's meters, then search, help, theme and settings), 72 px wide with icons only from 700 to 1239 px, and the
// slim top bar of before on a phone (below 700 px). One set of elements; styles.css lays it out for each width.
import { RefObject } from 'react'
import { wholePercent } from './format'
import { AppLink, Brand, SettingsMenu, Tabs } from './components'
import { ChipModel, DotKind, PillModel, chipLabel, pillLabel } from './pill'
import { placeHref, Place } from './router'
import { SETTINGS_HREF } from './route'
import { SearchLauncher, SearchPhoneButton } from './Search'
import { GpuBarView, gpuBarModel, shortGpuLabel } from './GpuBar'
import type { GpusData } from './runTypes'
import { useGpus } from './useRuns'
import type { Theme } from './theme'
import * as I from './icons'

const RING_R = 26
const RING_C = 2 * Math.PI * RING_R

/** The progress ring of the running card: a fraction, or a turning arc while a setup stage has no progress of its own. */
export function Ring({ bar, kind, label }: { bar: number | 'busy'; kind: DotKind; label: string }) {
  const busy = bar === 'busy'
  const frac = busy ? 0.25 : bar
  return (
    <span
      className={`rz-ring rz-ring--${kind}${busy ? ' rz-ring--busy' : ''}`}
      role="progressbar"
      aria-label={label}
      aria-valuenow={busy ? undefined : wholePercent(frac)}
    >
      <svg viewBox="0 0 60 60" aria-hidden>
        <circle className="rz-ring__track" cx="30" cy="30" r={RING_R} />
        <circle className="rz-ring__fill" cx="30" cy="30" r={RING_R} strokeDasharray={`${(frac * RING_C).toFixed(2)} ${RING_C.toFixed(2)}`} transform="rotate(-90 30 30)" />
      </svg>
      {!busy && <b className="rz-ring__pct rz-tnum" aria-hidden>{wholePercent(frac)}%</b>}
    </span>
  )
}

/** What is running now, as a link to Runs: a card with a ring in the rail, the ring alone in the narrow rail, and the
 *  pill of before on a phone. The words come from the pill's model (pill.ts), unchanged. */
export function RunCard({ m, stale, loading }: { m: PillModel; stale: boolean; loading: boolean }) {
  const idle = m.dot === 'neutral' && !m.stepText && m.bar == null
  // "Running" and "Idle" are told by the dot and the ring; every other state always shows its word
  const plain = loading || m.stateLabel === 'Running' || m.stateLabel === 'Idle'
  const cls = ['rz-runcard', stale || loading ? 'rz-runcard--stale' : '', idle ? 'rz-runcard--idle' : '', !m.stepText ? 'rz-runcard--nostep' : '', m.bar == null ? 'rz-runcard--noring' : '']
    .filter(Boolean)
    .join(' ')
  return (
    <AppLink href={placeHref('runs')} className={cls} title={stale ? `Reconnecting\n${m.tooltip}` : m.tooltip} label={pillLabel(m, stale, loading)}>
      {m.bar != null && !loading && <Ring bar={m.bar} kind={m.dot} label={m.setup ? 'Setup progress' : 'Progress'} />}
      <span className="rz-runcard__text">
        <span className={`rz-runcard__state rz-runcard__state--${m.dot}${plain ? ' rz-runcard__state--plain' : ''}`}>
          <span className={`rz-dot rz-runcard__dot rz-runcard__dot--${m.dot}${m.dot === 'running' && !stale ? ' rz-dot--pulse' : ''}`} aria-hidden />
          <span className="rz-runcard__word">{loading ? 'Connecting' : m.stateLabel}</span>
        </span>
        <b className="rz-runcard__name">{loading ? 'Connecting' : m.name}</b>
        {m.stepText && <span className="rz-runcard__step rz-tnum">{m.stepText}</span>}
        {m.etaText && (
          <span className="rz-runcard__eta rz-tnum">
            {m.etaText}
            <span className="rz-runcard__left"> left</span>
          </span>
        )}
        {stale && !loading && <span className="rz-runcard__reconnect">reconnecting</span>}
      </span>
    </AppLink>
  )
}

const pct = (f: number | null | undefined) => `${Math.round(Math.min(1, Math.max(0, f ?? 0)) * 100)}%`

/** This machine in the rail: each GPU's load and VRAM, the PC's memory, the free disk space (and the vast.ai credit).
 *  Nothing is drawn before the first reading. In the narrow rail only the little bars and the disk icon stay. */
export function RailMeters({ gpus, chip, rows, stale }: { gpus: GpusData | null; chip: ChipModel | null; rows: string; stale: boolean }) {
  const m = gpuBarModel(gpus)
  if (m.empty && !chip) return null
  return (
    <section className="rz-meters" aria-label="This machine">
      {m.lines.map((g) => (
        <div key={g.key} className="rz-meter" title={`${g.label}\nVRAM ${g.vram}\nLoad ${g.load}`}>
          <span className="rz-meter__row">
            <span className="rz-meter__name">{shortGpuLabel(g.label)}</span>
            <span className="rz-tnum">Load {g.load}</span>
          </span>
          <span className="rz-meter__row">
            <span>VRAM</span>
            <b className="rz-tnum">{g.vram}</b>
          </span>
          <span className="rz-meter__bar" aria-hidden><i style={{ width: pct(g.vramFrac) }} /></span>
        </div>
      ))}
      {m.ramText && (
        <div className="rz-meter" title={m.memory ?? undefined}>
          <span className="rz-meter__row">
            <span>Memory</span>
            <b className="rz-tnum">{m.ramText}</b>
          </span>
          <span className="rz-meter__bar" aria-hidden><i style={{ width: pct(m.ramFrac) }} /></span>
        </div>
      )}
      {chip && (
        <div className={`rz-meter rz-disk rz-disk--${chip.level}${stale ? ' rz-disk--stale' : ''}`} title={rows || 'Free disk space'} role="status" aria-label={chipLabel(chip, stale)}>
          <span className="rz-meter__row">
            <span className="rz-meter__name">
              {chip.cloud ? <I.Cloud className="rz-icon rz-disk__icon" aria-hidden /> : <I.HardDrive className="rz-icon rz-disk__icon" aria-hidden />}
              <span className="rz-disk__label">{chip.cloud ? 'vast.ai disk' : 'Disk'}</span>
            </span>
            <b className="rz-tnum rz-disk__free">
              {chip.level !== 'ok' && <I.Warn className="rz-icon" aria-hidden />}
              <span className="rz-disk__text">{chip.text}</span>
            </b>
          </span>
          {chip.credit && (
            <span className="rz-meter__row rz-disk__credit">
              <span>Credit</span>
              <b className="rz-tnum">{chip.credit}</b>
            </span>
          )}
        </div>
      )}
    </section>
  )
}

/** The meters with the live GPU reading: the reading moves every couple of seconds, so only this part draws again. */
function LiveMeters(p: { chip: ChipModel | null; rows: string; stale: boolean }) {
  return <RailMeters gpus={useGpus(true)} chip={p.chip} rows={p.rows} stale={p.stale} />
}

/** The phone's strip of GPUs and memory, read from the same live topic as the meters. */
function LiveGpuBar() {
  return <GpuBarView gpus={useGpus(true)} />
}

export interface RailProps {
  theme: Theme
  /** The current place; null on a page that belongs to none (Settings). */
  place: Place | null
  pill: PillModel
  chip: ChipModel | null
  /** The machine's disks, one per line, for the disk meter's tooltip. */
  rows: string
  stale: boolean
  loading: boolean
  help: boolean
  helpBtn: RefObject<HTMLButtonElement | null>
  onHelp: () => void
  onTheme: () => void
}

export function Rail(p: RailProps) {
  return (
    <div className="rz-head">
      <header className="rz-rail" role="banner">
        <Brand theme={p.theme} />
        <Tabs place={p.place} queued={p.pill.queuedText} />
        <div className="rz-rail__mid">
          <RunCard m={p.pill} stale={p.stale} loading={p.loading} />
          <LiveMeters chip={p.chip} rows={p.rows} stale={p.stale} />
        </div>
        <SearchLauncher />
        <div className="rz-rail__foot">
          {p.chip?.cloud && (
            <AppLink href={SETTINGS_HREF} className="rz-iconbtn rz-rail__models" title="Downloaded models: free disk space" label="Downloaded models: free disk space">
              <I.HardDrive className="rz-icon" aria-hidden />
            </AppLink>
          )}
          <SearchPhoneButton />
          <button ref={p.helpBtn} className="rz-iconbtn rz-help" aria-label="Help" aria-expanded={p.help} title="Help" onClick={p.onHelp}>
            <I.Help className="rz-icon" aria-hidden />
            <span className="rz-help__word" aria-hidden>Help</span>
          </button>
          <button className="rz-iconbtn rz-phone-only" aria-label="Help topics" title="Help topics" aria-expanded={p.help} onClick={p.onHelp}>
            <I.Help className="rz-icon" aria-hidden />
          </button>
          <button
            className="rz-iconbtn"
            aria-label={p.theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme'}
            title={p.theme === 'dark' ? 'Light theme' : 'Dark theme'}
            onClick={p.onTheme}
          >
            {p.theme === 'dark' ? <I.Sun className="rz-icon" aria-hidden /> : <I.Moon className="rz-icon" aria-hidden />}
          </button>
          <SettingsMenu />
        </div>
      </header>
      {/* a phone has no room for the meters in its top bar: the GPUs and memory wrap under it, as before */}
      <LiveGpuBar />
    </div>
  )
}
