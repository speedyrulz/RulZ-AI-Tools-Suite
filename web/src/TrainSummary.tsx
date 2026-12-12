// The summary of the Train page: the run's name, what will run, notes, issues, your changes, and the Start / Add to
// queue buttons. On a desktop it is the right-hand column; on a phone a bar above the bottom bar opens it as a sheet.
import { useEffect, useRef, useState, type Ref } from 'react'
import * as I from './icons'
import { navigate } from './nav'
import { runHref, RUNS_HREF } from './route'
import { toast } from './toast'
import { draftStore, runAction, type EstimatesState, type SummaryState } from './trainData'
import { setCount } from './TrainRunAs'
import { ItemView } from './TrainControls'
import { useTrain } from './trainCtx'
import { showNoiseCheck } from './guideModel'
import { holdText, sortIssues, valueText } from './trainModel'
import { useModal } from './ui'
import { ConfigMenu } from './TrainConfigMenu'
import { SendDialog } from './SendDialog'
import type { Summary, SummaryIssue } from './trainTypes'

export interface Actions {
  busy: 'start' | 'queue' | 'noise' | null
  /** The server's refusal text of the last click (the classic wording), or null. */
  refusal: string | null
  start: () => void
  queue: () => void
  /** The probe noise check: a Start for this click only, no training. A page without the button leaves it out. */
  noise?: () => void
  clear: () => void
}

/**
 * Start and Add to queue: send what waits, ask the server, open the run page on success. `rev` is the draft's: a refusal
 * belongs to the settings it was given for, and goes when they change (the person fixed what it named). After the page
 * was left, the answer is a toast: no state, no move to the run page.
 */
export function useActions(rev?: number): Actions {
  const [busy, setBusy] = useState<'start' | 'queue' | 'noise' | null>(null)
  const [refusal, setRefusal] = useState<{ text: string; rev: number | undefined } | null>(null)
  const lock = useRef(false)
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])
  const go = async (kind: 'start' | 'queue' | 'noise') => {
    if (lock.current) return
    lock.current = true
    setBusy(kind)
    setRefusal(null)
    const r = await runAction(kind)
    lock.current = false
    if (!alive.current) {
      toast(r.message, r.ok ? 'ok' : 'error')
      for (const n of r.notices ?? []) toast(n.message, 'info')
      return
    }
    setBusy(null)
    if (!r.ok) {
      setRefusal({ text: r.message, rev: r.rev })
      return
    }
    toast(r.message, 'ok')
    // what the server said besides: the emptied boxes that use their defaults
    for (const n of r.notices ?? []) toast(n.message, 'info')
    // a noise check is a Start: the run page opens
    if (kind !== 'queue') navigate(r.run ? runHref(r.run) : RUNS_HREF)
  }
  return { busy, refusal: refusal && refusal.rev === rev ? refusal.text : null, start: () => void go('start'), queue: () => void go('queue'), noise: () => void go('noise'), clear: () => setRefusal(null) }
}

export interface Gate {
  startCan: boolean
  startWhy: string
  queueCan: boolean
  queueWhy: string
  /** The issues to list: the summary's, else the draft's own. */
  issues: SummaryIssue[]
}

const OLD_SERVER = 'This server is too old to start a run from this page. Use the classic UI.'

/** What the buttons and the issue list say, from the summary or, while the server has none, from the draft. */
export function gate(summary: Summary | null, unsupported: boolean, draftIssues: { message: string }[], wait: string | null = null): Gate {
  if (summary) {
    if (wait) return { startCan: false, startWhy: wait, queueCan: false, queueWhy: wait, issues: sortIssues(summary.issues) }
    return { startCan: summary.start.can, startWhy: summary.start.why, queueCan: summary.queue.can, queueWhy: summary.queue.why, issues: sortIssues(summary.issues) }
  }
  const own: SummaryIssue[] = draftIssues.map((i) => ({ level: 'error', message: i.message, blocks: ['start', 'queue'] }))
  if (unsupported) return { startCan: false, startWhy: OLD_SERVER, queueCan: false, queueWhy: OLD_SERVER, issues: sortIssues(own) }
  const why = wait ?? 'Checking the settings...'
  return { startCan: false, startWhy: why, queueCan: false, queueWhy: why, issues: sortIssues(own) }
}

const LEVEL_ICON = { error: I.Error, warning: I.Warn, info: I.Info } as const
const LEVEL_WORD = { error: 'Error', warning: 'Warning', info: 'Note' } as const
const BLOCKS_TEXT: Record<string, string> = { start: 'Stops Start', queue: 'Stops Add to queue' }

function Issue({ i }: { i: SummaryIssue }) {
  const Icon = LEVEL_ICON[i.level] ?? I.Info
  return (
    <li className={`sp-issue sp-issue--${i.level}`}>
      <Icon className="rz-icon" aria-hidden />
      <span>
        <span className="rz-sr">{LEVEL_WORD[i.level]}: </span>
        {i.message}
        {i.blocks && i.blocks.length > 0 && <small className="sp-issue__blocks">{i.blocks.map((b) => BLOCKS_TEXT[b] ?? b).join(', ')}</small>}
      </span>
    </li>
  )
}

function Changes({ s }: { s: Summary }) {
  const [all, setAll] = useState(false)
  const list = all ? s.changes : s.changes.slice(0, 4)
  if (!s.changes.length) return null
  return (
    <section className="sp-sec" aria-label="Your changes">
      <h3 className="sp-h">Your changes</h3>
      <ul className="sp-chg">
        {list.map((c) => (
          <li key={c.key}>
            <span className="sp-chg__name">{c.label}</span>
            <span className="sp-chg__val" title={`${valueText(c.value)} (the app would use ${valueText(c.app)})`}>{valueText(c.value)}</span>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Reset ${c.label} to ${valueText(c.app)}`} title={`Reset to ${valueText(c.app)}`} onClick={() => draftStore.reset(c.key)}>
              <I.RotateCcw className="rz-icon" aria-hidden />
            </button>
          </li>
        ))}
      </ul>
      {s.changes.length > 4 && (
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? 'Show fewer' : `Show ${s.changes.length - 4} more`}
        </button>
      )}
    </section>
  )
}

/** "Start" or, for a set of several seeds, "Start 3 runs". */
const runsText = (word: string, n: number) => (n >= 2 ? `${word} ${n} runs` : word)

const LEVEL_MARK = { ok: I.Check, warn: I.Warn, unknown: I.Help } as const
/** The word a screen reader hears for a line's level: only the VRAM line is about fitting. */
const levelSay = (k: 'vram' | 'time' | 'disk', level: string): string => (level === 'ok' ? (k === 'vram' ? 'Fits' : 'Estimated') : level === 'warn' ? 'Warning' : 'Unknown')
const LINES = [['vram', 'VRAM'], ['time', 'Time'], ['disk', 'Disk']] as const

/** Rough VRAM / Time / Disk lines from GET /draft/estimates. They never block typing or Start. */
function Estimates({ st }: { st: EstimatesState | undefined }) {
  if (!st || (!st.data && !st.failed)) return null
  return (
    <section className="sp-sec" aria-label="Estimates" data-loading={st.loading || undefined}>
      <h3 className="sp-h">Estimates</h3>
      {st.failed ? (
        <p className="sp-note sp-est__off">Estimates unavailable</p>
      ) : st.data && (
        <>
          <ul className="sp-est">
            {LINES.map(([k, label]) => {
              const e = st.data![k]
              const Mark = LEVEL_MARK[e.level] ?? I.Help
              return (
                <li key={k} className={`sp-est__l sp-est__l--${e.level}`} data-est={k} data-level={e.level}>
                  <Mark className="rz-icon sp-est__m" aria-hidden />
                  <span className="sp-est__t">
                    <b>{label}</b>
                    <span className="rz-sr"> ({levelSay(k, e.level)})</span>
                    {' '}{e.text}
                    {e.basis && <small className="sp-issue__blocks sp-est__basis">{e.basis}</small>}
                  </span>
                </li>
              )
            })}
          </ul>
          <p className="sp-note sp-est__rough">Rough guesses from past runs on this PC.</p>
        </>
      )}
    </section>
  )
}

/** Send to vast.ai does not depend on Start's gate (busy GPUs, a run on this PC, this PC's VRAM): it needs a loaded draft that is not a seeds run set; the preview shows the server's own blockers. */
export function sendGate(draft: { id?: string; run_as?: { mode?: string } | null } | null | undefined, hold: string | null = null): { can: boolean; why: string } {
  if (!draft || !draft.id) return { can: false, why: 'The settings are still loading.' }
  if (hold) return { can: false, why: hold } // an edit not saved yet: the preview would read older rows
  if (draft.run_as?.mode === 'seeds') return { can: false, why: 'A set of several seeds cannot be sent yet. Switch Run as to one run.' }
  return { can: true, why: '' }
}

export function Buttons({ g, a, later, noise, runs = 0, send = { can: true, why: '' } }: { g: Gate; a: Actions; later?: string; noise?: boolean; runs?: number; send?: { can: boolean; why: string } }) {
  const sameWhy = g.startWhy === g.queueWhy
  const [sending, setSending] = useState(false)
  return (
    <div className="sp-btns">
      {a.refusal && <p className="sp-refusal" role="alert"><I.Error className="rz-icon" aria-hidden />{a.refusal}</p>}
      <button type="button" className="rz-btn rz-btn--primary rz-btn--lg sp-start" disabled={!g.startCan || a.busy != null} onClick={a.start}>
        <I.Play className="rz-icon" aria-hidden />{a.busy === 'start' ? 'Starting...' : runsText('Start', runs)}
      </button>
      {!g.startCan && g.startWhy && <p className="sp-why">{g.startWhy}</p>}
      <div className="sp-pair">
        <button type="button" className="rz-btn rz-btn--secondary sp-queue" disabled={!g.queueCan || a.busy != null} onClick={a.queue}>
          <I.ListPlus className="rz-icon" aria-hidden />{a.busy === 'queue' ? 'Adding...' : runs >= 2 ? `Queue ${runs} runs` : 'Add to queue'}
        </button>
        <ConfigMenu />
      </div>
      {!g.queueCan && g.queueWhy && !sameWhy && <p className="sp-why">{g.queueWhy}</p>}
      <button type="button" className="rz-btn rz-btn--secondary sp-send" disabled={!send.can || a.busy != null} title={!send.can ? send.why || undefined : 'Run these settings on a vast.ai instance'} onClick={() => setSending(true)}>
        <I.Send className="rz-icon" aria-hidden />Send to vast.ai
      </button>
      {sending && <SendDialog onClose={() => setSending(false)} />}
      {/* its own rule: LoRA files listed (the caller's `noise`) and nothing running; it needs no datasets and no steps, so the
          normal Start's gate does not apply, and the server's 409 `refused` text explains anything else */}
      {noise && a.noise && (
        <button type="button" className="rz-btn rz-btn--secondary sp-noise" disabled={a.busy != null} onClick={a.noise}
          title="Draws the probes of the LoRA files you listed, with no training, to measure how much the likeness score moves by chance.">
          <I.Activity className="rz-icon" aria-hidden />{a.busy === 'noise' ? 'Starting the check...' : 'Check probe noise'}
        </button>
      )}
      {later && <p className="sp-later">{later}</p>}
    </div>
  )
}

/** The whole summary: scrolls in its column; the buttons stay at the bottom. */
export function SummaryPanel({ st, a }: { st: SummaryState; a: Actions }) {
  const ctx = useTrain()
  const s = st.summary
  const g = gate(s, st.unsupported, ctx.draft.issues, holdText(ctx.unsent) ?? st.wait ?? null)
  return (
    <div className="sp">
      <div className="sp-scroll">
        {ctx.layout.summaryItems.length > 0 && (
          <section className="sp-sec sp-name" aria-label="Run name">
            {ctx.layout.summaryItems.map((it) => <ItemView key={it.id} item={it} />)}
          </section>
        )}
        {s && s.rows.length > 0 && (
          <section className="sp-sec" aria-label="What will run">
            <h3 className="sp-h">What will run</h3>
            <dl className="sp-rows">
              {s.rows.map((r, i) => (
                <div key={i} className="sp-row">
                  <dt>{r.label}</dt>
                  <dd>{r.text}</dd>
                </div>
              ))}
            </dl>
          </section>
        )}
        <Estimates st={ctx.estimates} />
        {s && (s.notes.steps || s.notes.race || s.notes.noise) && (
          <section className="sp-sec" aria-label="Notes">
            {[s.notes.steps, s.notes.race, s.notes.noise].filter(Boolean).map((n, i) => <p key={i} className="sp-note">{n}</p>)}
          </section>
        )}
        {g.issues.length > 0 && (
          <section className="sp-sec" aria-label="Issues">
            <h3 className="sp-h">Issues</h3>
            <ul className="sp-issues">{g.issues.map((i, n) => <Issue key={`${n}-${i.message}`} i={i} />)}</ul>
          </section>
        )}
        {s && <Changes s={s} />}
        {!s && st.unsupported && <p className="sp-note">This server has no summary yet; only the settings' own problems are listed.</p>}
      </div>
      <div className="sp-foot"><Buttons g={g} a={a} later={s?.later} noise={showNoiseCheck(ctx.draft)} runs={setCount(ctx.draft, ctx.shown)} send={sendGate(ctx.draft, holdText(ctx.unsent))} /></div>
    </div>
  )
}

/**
 * The phone's summary (and a narrow desktop's): the bar, or while the sheet is open the sheet alone, so only one Start is
 * drawn. The sheet is a modal dialog; closing it puts the focus back on the bar's button.
 */
export function PhoneSummary({ st, a, open, onOpen, onClose }: { st: SummaryState; a: Actions; open: boolean; onOpen: () => void; onClose: () => void }) {
  const barBtn = useRef<HTMLButtonElement>(null)
  const wasOpen = useRef(open)
  useEffect(() => {
    if (wasOpen.current && !open) barBtn.current?.focus()
    wasOpen.current = open
  }, [open])
  if (!open) return <SummaryBar st={st} a={a} onOpen={onOpen} btn={barBtn} />
  return <Sheet st={st} a={a} onClose={onClose} />
}

function Sheet({ st, a, onClose }: { st: SummaryState; a: Actions; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null)
  useModal(box, onClose)
  return (
    <div className="tp-sheet" role="dialog" aria-modal="true" aria-label="Summary" ref={box}>
      <div className="tp-sheet__head">
        <h2 className="tp-sheet__t">Summary</h2>
        <button type="button" className="rz-iconbtn" aria-label="Close the summary" onClick={onClose}><I.X className="rz-icon" aria-hidden /></button>
      </div>
      <SummaryPanel st={st} a={a} />
    </div>
  )
}

/** The bar above the bottom bar: the first issue or "Ready", and Start. */
export function SummaryBar({ st, a, onOpen, btn }: { st: SummaryState; a: Actions; onOpen: () => void; btn?: Ref<HTMLButtonElement> }) {
  const ctx = useTrain()
  const hold = holdText(ctx.unsent)
  const g = gate(st.summary, st.unsupported, ctx.draft.issues, hold ?? st.wait ?? null)
  // what blocks Start comes first: the hold's "Fix <setting> first", then the first issue
  const first = hold ? undefined : g.issues[0]
  const text = hold ?? (first ? first.message : g.startCan ? 'Ready' : g.startWhy)
  const Icon = hold ? I.Warn : first ? LEVEL_ICON[first.level] : g.startCan ? I.Check : I.Info
  const rest = hold ? g.issues.length : g.issues.length - 1
  const more = rest > 0 ? `and ${rest} more` : ''
  const level = hold ? 'warning' : first?.level
  return (
    <div className="tp-bar">
      <button ref={btn} type="button" className={`tp-bar__txt${level ? ` tp-bar__txt--${level}` : ''}`} onClick={onOpen} aria-label={`Open the summary: ${text}${more ? ` ${more}` : ''}`}>
        <Icon className="rz-icon" aria-hidden />
        <span className="tp-bar__line">{text}</span>
        {more && <span className="tp-bar__more">{more}</span>}
        <I.ChevronUp className="rz-icon" aria-hidden />
      </button>
      <button type="button" className="rz-btn rz-btn--primary rz-btn--lg tp-bar__start" disabled={!g.startCan || a.busy != null} onClick={a.start}>
        <I.Play className="rz-icon" aria-hidden />{a.busy === 'start' ? 'Starting' : runsText('Start', setCount(ctx.draft, ctx.shown))}
      </button>
    </div>
  )
}
