// The summary of the Train page: the run's name, what will run, notes, issues, your changes, and the Start / Add to
// queue buttons. On a desktop it is the right-hand column; on a phone a bar above the bottom bar opens it as a sheet.
import { useRef, useState } from 'react'
import * as I from './icons'
import { navigate } from './nav'
import { runHref, RUNS_HREF } from './route'
import { toast } from './toast'
import { draftStore, runAction, type SummaryState } from './trainData'
import { ItemView } from './TrainControls'
import { useTrain } from './trainCtx'
import { sortIssues, valueText } from './trainModel'
import type { Summary, SummaryIssue } from './trainTypes'

export interface Actions {
  busy: 'start' | 'queue' | null
  /** The server's refusal text of the last click (the classic wording), or null. */
  refusal: string | null
  start: () => void
  queue: () => void
  clear: () => void
}

/** Start and Add to queue: send what waits, ask the server, open the run page on success. */
export function useActions(): Actions {
  const [busy, setBusy] = useState<'start' | 'queue' | null>(null)
  const [refusal, setRefusal] = useState<string | null>(null)
  const lock = useRef(false)
  const go = async (kind: 'start' | 'queue') => {
    if (lock.current) return
    lock.current = true
    setBusy(kind)
    setRefusal(null)
    const r = await runAction(kind)
    lock.current = false
    setBusy(null)
    if (!r.ok) {
      setRefusal(r.message)
      return
    }
    toast(r.message, 'ok')
    if (kind === 'start') navigate(r.run ? runHref(r.run) : RUNS_HREF)
  }
  return { busy, refusal, start: () => void go('start'), queue: () => void go('queue'), clear: () => setRefusal(null) }
}

export interface Gate {
  startCan: boolean
  startWhy: string
  queueCan: boolean
  queueWhy: string
  /** The issues to list: the summary's, else the draft's own. */
  issues: SummaryIssue[]
}

const OLD_SERVER = 'This server is too old to start a run from this page. Use the classic page.'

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
            <span className="sp-chg__val" title={`The app would use ${valueText(c.app)}`}>{valueText(c.value)}</span>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Reset ${c.label} to ${valueText(c.app)}`} title={`Reset to ${valueText(c.app)}`} onClick={() => draftStore.reset(c.key)}>
              <I.RotateCcw className="rz-icon" aria-hidden />
            </button>
          </li>
        ))}
      </ul>
      {s.changes.length > 4 && (
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-expanded={all} onClick={() => setAll(!all)}>
          {all ? 'Show fewer' : `and ${s.changes.length - 4} more`}
        </button>
      )}
    </section>
  )
}

export function Buttons({ g, a }: { g: Gate; a: Actions }) {
  const sameWhy = g.startWhy === g.queueWhy
  return (
    <div className="sp-btns">
      {a.refusal && <p className="sp-refusal" role="alert"><I.Error className="rz-icon" aria-hidden />{a.refusal}</p>}
      <button type="button" className="rz-btn rz-btn--primary rz-btn--lg sp-start" disabled={!g.startCan || a.busy != null} onClick={a.start}>
        <I.Play className="rz-icon" aria-hidden />{a.busy === 'start' ? 'Starting...' : 'Start'}
      </button>
      {!g.startCan && g.startWhy && <p className="sp-why">{g.startWhy}</p>}
      <button type="button" className="rz-btn rz-btn--secondary sp-queue" disabled={!g.queueCan || a.busy != null} onClick={a.queue}>
        <I.ListPlus className="rz-icon" aria-hidden />{a.busy === 'queue' ? 'Adding...' : 'Add to queue'}
      </button>
      {!g.queueCan && g.queueWhy && !sameWhy && <p className="sp-why">{g.queueWhy}</p>}
    </div>
  )
}

/** The whole summary: scrolls in its column; the buttons stay at the bottom. */
export function SummaryPanel({ st, a }: { st: SummaryState; a: Actions }) {
  const ctx = useTrain()
  const s = st.summary
  const g = gate(s, st.unsupported, ctx.draft.issues, st.wait ?? null)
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
      <div className="sp-foot"><Buttons g={g} a={a} /></div>
    </div>
  )
}

/** The phone's summary: the bar, or while the sheet is open the sheet alone, so only one Start is drawn. */
export function PhoneSummary({ st, a, open, onOpen, onClose }: { st: SummaryState; a: Actions; open: boolean; onOpen: () => void; onClose: () => void }) {
  if (!open) return <SummaryBar st={st} a={a} onOpen={onOpen} />
  return (
    <div className="tp-sheet" role="dialog" aria-modal="true" aria-label="Summary">
      <div className="tp-sheet__head">
        <h2 className="tp-sheet__t">Summary</h2>
        <button type="button" className="rz-iconbtn" aria-label="Close the summary" onClick={onClose}><I.X className="rz-icon" aria-hidden /></button>
      </div>
      <SummaryPanel st={st} a={a} />
    </div>
  )
}

/** The phone's bar above the bottom bar: the first issue or "Ready", and Start. */
export function SummaryBar({ st, a, onOpen }: { st: SummaryState; a: Actions; onOpen: () => void }) {
  const ctx = useTrain()
  const g = gate(st.summary, st.unsupported, ctx.draft.issues, st.wait ?? null)
  const first = g.issues[0]
  const text = first ? first.message : g.startCan ? 'Ready' : g.startWhy
  const Icon = first ? LEVEL_ICON[first.level] : g.startCan ? I.Check : I.Info
  const more = g.issues.length > 1 ? ` and ${g.issues.length - 1} more` : ''
  return (
    <div className="tp-bar">
      <button type="button" className={`tp-bar__txt${first ? ` tp-bar__txt--${first.level}` : ''}`} onClick={onOpen} aria-label={`Open the summary: ${text}${more}`}>
        <Icon className="rz-icon" aria-hidden />
        <span className="tp-bar__line">{text}{more}</span>
        <I.ChevronUp className="rz-icon" aria-hidden />
      </button>
      <button type="button" className="rz-btn rz-btn--primary rz-btn--lg tp-bar__start" disabled={!g.startCan || a.busy != null} onClick={a.start}>
        <I.Play className="rz-icon" aria-hidden />{a.busy === 'start' ? 'Starting' : 'Start'}
      </button>
    </div>
  )
}
