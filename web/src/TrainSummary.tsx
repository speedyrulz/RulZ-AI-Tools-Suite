// The summary of the Train page, drawn as the "Your run" ticket (board B1 of docs/new-ui-overhaul-plan.md): the run's
// name, its output folder (folded under the name), a row per part of the run with a tick or an amber mark, everything
// that will run (folded), the estimates, issues, your changes, one status line and the Start / Add to queue / Config /
// Send to vast.ai buttons. Beside a wide page it is the right-hand column; below that a bar opens it as a sheet.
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
import { fixLink, fixPart, shownIssues, shownWhy, type Fix, type ShownIssue } from './blockers'
import { emptyUses, holdText, numText, sortIssues, valueText, type Layout, type SectionId } from './trainModel'
import { filledDraft, folderName, runParts } from './trainParts'
import { useModal } from './ui'
import { ConfigMenu } from './TrainConfigMenu'
import { SaladSendDialog } from './SaladSendDialog'
import { SendDialog } from './SendDialog'
import { useSaladOn } from './useSalad'
import { driveLoraText } from './driveLibraryModel'
import { ColabDialog } from './ColabDialog'
import type { Summary, SummaryChange, SummaryIssue } from './trainTypes'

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
  /** The issues to list: the summary's, else the draft's own; the wordings of one cause as one line (blockers.ts). */
  issues: ShownIssue[]
}

const OLD_SERVER = 'This server is too old to start a run from this page. Use the classic UI.'

/** What the buttons and the issue list say, from the summary or, while the server has none, from the draft. */
export function gate(summary: Summary | null, unsupported: boolean, draftIssues: { message: string }[], wait: string | null = null): Gate {
  if (summary) {
    const issues = shownIssues(sortIssues(summary.issues), summary.queue.can)
    if (wait) return { startCan: false, startWhy: wait, queueCan: false, queueWhy: wait, issues }
    return { startCan: summary.start.can, startWhy: summary.start.why, queueCan: summary.queue.can, queueWhy: summary.queue.why, issues }
  }
  const own: SummaryIssue[] = draftIssues.map((i) => ({ level: 'error', message: i.message, blocks: ['start', 'queue'] }))
  if (unsupported) return { startCan: false, startWhy: OLD_SERVER, queueCan: false, queueWhy: OLD_SERVER, issues: shownIssues(sortIssues(own)) }
  const why = wait ?? 'Checking the settings...'
  return { startCan: false, startWhy: why, queueCan: false, queueWhy: why, issues: shownIssues(sortIssues(own)) }
}

const LEVEL_ICON = { error: I.Error, warning: I.Warn, info: I.Info } as const
const LEVEL_WORD = { error: 'Error', warning: 'Warning', info: 'Note' } as const
const BLOCKS_TEXT: Record<string, string> = { start: 'Stops Start', queue: 'Stops Add to queue' }

/** Where a fix's link goes: to a part of the run through the page's own way there (`onPart`), or to another page. */
export type GoTo = (fix: Fix) => void
/** The page's way to a part of the run; `key`: the setting to show there (the page opens it where the part's card does not draw it). */
export type OnPart = (id: SectionId, key?: string) => void

/** The way to a fix from a ticket: null where the page gives no way to a part and the fix is one. */
export function useGoTo(layout: Layout | null, onPart?: OnPart): { link: (fix: Fix | null) => string | null; go: GoTo } {
  const link = (fix: Fix | null): string | null => {
    if (!fix) return null
    if (!('href' in fix.go) && !onPart) return null
    return fixLink(fix.go, layout)
  }
  const go: GoTo = (fix) => {
    if ('href' in fix.go) return navigate(fix.go.href)
    const part = fixPart(fix.go, layout)
    if (part && onPart) onPart(part, 'key' in fix.go ? fix.go.key : undefined)
  }
  return { link, go }
}

/** The link under a line that says what is wrong: "Go to Dataset". A button: it moves within the page as often as it leaves it. */
function FixLink({ fix, to }: { fix: Fix | null; to: ReturnType<typeof useGoTo> }) {
  const text = to.link(fix)
  if (!fix || !text) return null
  return (
    <button type="button" className="sp-go" data-fix={fix.rule} onClick={() => to.go(fix)}>
      {text}<I.ArrowRight className="rz-icon" aria-hidden />
    </button>
  )
}

function Issue({ i, to }: { i: ShownIssue; to: ReturnType<typeof useGoTo> }) {
  const Icon = LEVEL_ICON[i.level] ?? I.Info
  return (
    <li className={`sp-issue sp-issue--${i.level}`} data-rule={i.fix?.rule}>
      <Icon className="rz-icon" aria-hidden />
      <span>
        <span className="rz-sr">{LEVEL_WORD[i.level]}: </span>
        {i.message}
        {i.blocks.length > 0 && <small className="sp-issue__blocks">{i.blocks.map((b) => BLOCKS_TEXT[b] ?? b).join(', ')}</small>}
        <FixLink fix={i.fix} to={to} />
        {/* the page's own line stands for these: the checks' words, as they came */}
        {i.said.length > 0 && (
          <details className="sp-said">
            <summary>{i.said.length === 1 ? 'What the check said' : `What the ${i.said.length} checks said`}</summary>
            <ul>{i.said.map((t) => <li key={t}>{t}</li>)}</ul>
          </details>
        )}
      </span>
    </li>
  )
}

/** A changed value in a few words: dataset rows by their folder ("anna", "3 folders"), anything else as `valueText` has it. */
export function changeText(v: unknown): string {
  if (Array.isArray(v) && v.length > 0 && v.every((r) => r != null && typeof r === 'object' && typeof (r as { path?: unknown }).path === 'string' && (r as { path: string }).path !== '')) {
    return v.length === 1 ? folderName((v[0] as { path: string }).path) : `${v.length} folders`
  }
  return driveLoraText(v) ?? valueText(v)
}

function Changes({ s }: { s: Summary }) {
  const { schema } = useTrain()
  const [all, setAll] = useState(false)
  // an emptied number box is not "none": the run uses the setting's default
  const now = (c: SummaryChange): string => {
    const uses = c.value == null ? emptyUses(c.key, schema) : null
    return uses == null ? changeText(c.value) : `empty, uses ${numText(uses)}`
  }
  const list = all ? s.changes : s.changes.slice(0, 4)
  if (!s.changes.length) return null
  return (
    <section className="sp-sec" aria-label="Your changes">
      <h3 className="sp-h">Your changes</h3>
      <ul className="sp-chg">
        {list.map((c) => (
          <li key={c.key}>
            <span className="sp-chg__name">{c.label}</span>
            <span className="sp-chg__val" title={`${now(c)} (the app would use ${changeText(c.app)})`}>{now(c)}</span>
            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Reset ${c.label} to ${changeText(c.app)}`} title={`Reset to ${changeText(c.app)}`} onClick={() => draftStore.reset(c.key)}>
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
const LINES = [['vram', 'VRAM', I.Cpu], ['time', 'Time', I.Clock], ['disk', 'Disk', I.HardDrive]] as const

/**
 * Rough VRAM / Time / Disk tiles from GET /draft/estimates. They never block typing or Start. Each tile prints the
 * server's own sentence: no number is read out of it.
 */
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
            {LINES.map(([k, label, Icon]) => {
              const e = st.data![k]
              const Mark = LEVEL_MARK[e.level] ?? I.Help
              return (
                <li key={k} className={`sp-est__l sp-est__l--${e.level}`} data-est={k} data-level={e.level}>
                  <span className="rz-tint sp-est__i"><Icon className="rz-icon" aria-hidden /></span>
                  <span className="sp-est__t">
                    <b>{label}</b>
                    <span className="rz-sr"> ({levelSay(k, e.level)})</span>
                    {' '}{e.text}
                    {/* how the guess is made: the long sentence, one click away */}
                    {e.basis && (
                      <details className="sp-said sp-est__basis">
                        <summary>How this is worked out</summary>
                        <p>{e.basis}</p>
                      </details>
                    )}
                  </span>
                  <Mark className="rz-icon sp-est__m" aria-hidden />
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

/** The ticket's rows: one per part of the run, with a tick or an amber mark. A row is a button where the page gives a way to its part. */
function Parts({ onPart }: { onPart?: OnPart }) {
  const ctx = useTrain()
  const parts = runParts(filledDraft(ctx.draft, ctx.schema), ctx.layout, ctx.counts ?? {}, ctx.schema?.guide)
  if (!parts.length) return null
  return (
    <ul className="sp-parts" aria-label="The parts of this run">
      {parts.map((p) => {
        const body = (
          <>
            <span className={`sp-part__m sp-part__m--${p.state}`} aria-hidden>{p.state === 'ok' ? <I.Check className="rz-icon" /> : '!'}</span>
            <span className="sp-part__n">{p.name}</span>
            <span className="sp-part__v">{p.state === 'warn' && <span className="rz-sr">Needs attention: </span>}{p.value}</span>
          </>
        )
        return (
          <li key={p.id} className="sp-part" data-part={p.id} data-state={p.state}>
            {onPart ? <button type="button" className="sp-part__b" onClick={() => onPart(p.id)}>{body}</button> : <span className="sp-part__b">{body}</span>}
          </li>
        )
      })}
    </ul>
  )
}

/** Send to vast.ai does not depend on Start's gate (busy GPUs, a run on this PC, this PC's VRAM): it needs a loaded draft that is not a seeds run set; the preview shows the server's own blockers. */
export function sendGate(draft: { id?: string; run_as?: { mode?: string } | null } | null | undefined, hold: string | null = null): { can: boolean; why: string } {
  if (!draft || !draft.id) return { can: false, why: 'The settings are still loading.' }
  if (hold) return { can: false, why: hold } // an edit not saved yet: the preview would read older rows
  if (draft.run_as?.mode === 'seeds') return { can: false, why: 'A set of several seeds cannot be sent yet. Switch Run as to one run.' }
  return { can: true, why: '' }
}

/**
 * A pressed button that goes off while it works (or while its answer is checked) loses the focus to the page, and the
 * next Tab starts from the top: once it is on again it gets the focus back, unless the person went elsewhere meanwhile.
 */
function useFocusBack(on: boolean): (e: { currentTarget: HTMLElement }) => void {
  const pressed = useRef<HTMLElement | null>(null)
  useEffect(() => {
    const el = pressed.current
    if (!on || !el) return
    if (el.isConnected && document.activeElement === document.body) el.focus({ preventScroll: true })
    pressed.current = null
  }, [on])
  return (e) => { pressed.current = e.currentTarget }
}

export function Buttons({ g, a, later, noise, runs = 0, send = { can: true, why: '' }, checking = false, to }: { g: Gate; a: Actions; later?: string; noise?: boolean; runs?: number; send?: { can: boolean; why: string }; checking?: boolean; to?: ReturnType<typeof useGoTo> }) {
  // what holds each button, as the page says it (blockers.ts): the line and, where the page knows the way, a link
  const startWhy = shownWhy(g.startWhy, g.queueCan)
  const queueWhy = shownWhy(g.queueWhy, g.queueCan)
  const sameWhy = startWhy.text === queueWhy.text
  const listed = g.issues.some((i) => i.message === queueWhy.text)
  const startBack = useFocusBack(g.startCan)
  const queueBack = useFocusBack(g.queueCan)
  const [sending, setSending] = useState(false)
  const [colab, setColab] = useState(false)
  const salad = useSaladOn()
  const [toSalad, setToSalad] = useState(false)
  return (
    <div className="sp-btns">
      {a.refusal && <p className="sp-refusal" role="alert"><I.Error className="rz-icon" aria-hidden />{a.refusal}</p>}
      {/* the one status line: ready, or what holds Start back (the server's own words, or the page's line for a cause it knows) */}
      {g.startCan
        ? <p className="sp-status sp-status--ok"><I.Check className="rz-icon" aria-hidden />Ready to start</p>
        : g.startWhy && <p className={`sp-status sp-why${checking ? ' sp-status--wait' : ''}`}>{checking ? <I.Clock className="rz-icon" aria-hidden /> : <I.Warn className="rz-icon" aria-hidden />}<span>{startWhy.text}{!checking && to && <FixLink fix={startWhy.fix} to={to} />}</span></p>}
      <button type="button" className="rz-btn rz-btn--primary rz-btn--lg sp-start" disabled={!g.startCan} aria-disabled={a.busy != null || undefined} onClick={(e) => { startBack(e); a.start() }}>
        <I.Play className="rz-icon" aria-hidden />{a.busy === 'start' ? 'Starting...' : runsText('Start', runs)}
      </button>
      <div className="sp-pair">
        <button type="button" className="rz-btn rz-btn--secondary sp-queue" disabled={!g.queueCan} aria-disabled={a.busy != null || undefined} title={!g.queueCan ? queueWhy.text || undefined : undefined} onClick={(e) => { queueBack(e); a.queue() }}>
          <I.ListPlus className="rz-icon" aria-hidden />{a.busy === 'queue' ? 'Adding...' : runs >= 2 ? `Queue ${runs} runs` : 'Add to queue'}
        </button>
        <ConfigMenu />
        <button type="button" className="rz-btn rz-btn--secondary sp-send" disabled={!send.can || a.busy != null} title={!send.can ? send.why || undefined : 'Run these settings on a vast.ai instance'} onClick={() => setSending(true)}>
          <I.Send className="rz-icon" aria-hidden />Send to vast.ai
        </button>
        {salad && (
          <button type="button" className="rz-btn rz-btn--secondary sp-salad" disabled={!send.can || a.busy != null} title={!send.can ? send.why || undefined : 'Run these settings on a SaladCloud machine'} onClick={() => setToSalad(true)}>
            <I.Send className="rz-icon" aria-hidden />Send to SaladCloud
          </button>
        )}
        {/* not under Send's gate: a finished run can be brought back whatever the draft holds (the window says what stops packing) */}
        <button type="button" className="rz-btn rz-btn--secondary sp-colab" disabled={a.busy != null} title="Pack these settings for a Google Colab notebook, and bring its results back" onClick={() => setColab(true)}>
          <I.Cloud className="rz-icon" aria-hidden />Google Colab
        </button>
      </div>
      {/* why Add to queue is off, where the status line and the issue list above do not say it already */}
      {!g.queueCan && g.queueWhy && !sameWhy && !listed && <p className="sp-why sp-why--queue">{queueWhy.text}</p>}
      {sending && <SendDialog onClose={() => setSending(false)} />}
      {toSalad && <SaladSendDialog onClose={() => setToSalad(false)} />}
      {colab && <ColabDialog onClose={() => setColab(false)} />}
      {/* its own rule: LoRA files listed (the caller's `noise`) and nothing running; it needs no datasets and no steps, so the
          normal Start's gate does not apply, and the server's 409 `refused` text explains anything else */}
      {noise && a.noise && (
        <button type="button" className="rz-btn rz-btn--secondary sp-noise" aria-disabled={a.busy != null || undefined} onClick={a.noise}
          title="Draws the probes of the LoRA files you listed, with no training, to measure how much the likeness score moves by chance.">
          <I.Activity className="rz-icon" aria-hidden />{a.busy === 'noise' ? 'Starting the check...' : 'Check probe noise'}
        </button>
      )}
      {later && <p className="sp-later">{later}</p>}
    </div>
  )
}

/** True while the output folder must show: a change to it waits, was refused, or it holds an issue. */
function folderNeedsEye(ctx: ReturnType<typeof useTrain>, keys: string[]): boolean {
  return keys.some((k) => k in ctx.unsent || (ctx.marks[k]?.length ?? 0) > 0 || ctx.draft.issues.some((i) => (i.key ?? i.field) === k))
}

/** The whole summary: scrolls in its column; the status line and the buttons stay at the bottom. `onPart` goes to a part of the run. */
export function SummaryPanel({ st, a, onPart }: { st: SummaryState; a: Actions; onPart?: OnPart }) {
  const ctx = useTrain()
  const s = st.summary
  const hold = holdText(ctx.unsent)
  const g = gate(s, st.unsupported, ctx.draft.issues, hold ?? st.wait ?? null)
  // the name stays in view; every other "Summary panel" setting (the output folder) folds under it
  const [name, ...rest] = ctx.layout.summaryItems
  const restKeys = rest.flatMap((it) => it.controls)
  const forced = folderNeedsEye(ctx, restKeys)
  const [folder, setFolder] = useState(false)
  const out = restKeys.map((k) => ctx.shown[k] ?? ctx.draft.values[k]).filter((v) => typeof v === 'string' && v !== '').join(', ')
  const extra = s ? [s.notes.race, s.notes.noise].filter(Boolean) : []
  const to = useGoTo(ctx.layout, onPart)
  return (
    <div className="sp">
      <div className="sp-scroll">
        {name && (
          <section className="sp-sec sp-name" aria-label="Run name">
            <ItemView item={name} />
            {rest.length > 0 && (
              <details className="sp-fold sp-out" open={forced || folder} onToggle={(e) => setFolder((e.currentTarget as HTMLDetailsElement).open)}>
                <summary><I.Folder className="rz-icon" aria-hidden /><span className="sp-fold__t">Saved in <b>{out || 'the output folder'}</b></span><span className="sp-fold__do">Change</span></summary>
                <div className="sp-fold__body">{rest.map((it) => <ItemView key={it.id} item={it} />)}</div>
              </details>
            )}
          </section>
        )}
        <section className="sp-sec" aria-label="What will run">
          <Parts onPart={onPart} />
          {s && s.notes.steps && <p className="sp-note sp-steps">{s.notes.steps}</p>}
          {s && s.rows.length > 0 && (
            <details className="sp-fold sp-all">
              <summary><span className="sp-fold__t">Show everything that will run</span><I.ChevronRight className="rz-icon sp-fold__chev" aria-hidden /></summary>
              <div className="sp-fold__body">
                <dl className="sp-rows">
                  {s.rows.map((r, i) => (
                    <div key={i} className="sp-row">
                      <dt>{r.label}</dt>
                      <dd>{r.text}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            </details>
          )}
        </section>
        {extra.length > 0 && (
          <section className="sp-sec" aria-label="Notes">
            {extra.map((n, i) => <p key={i} className="sp-note">{n}</p>)}
          </section>
        )}
        <Estimates st={ctx.estimates} />
        {g.issues.length > 0 && (
          <section className="sp-sec" aria-label="Issues">
            <h3 className="sp-h">Issues</h3>
            <ul className="sp-issues">{g.issues.map((i, n) => <Issue key={`${n}-${i.message}`} i={i} to={to} />)}</ul>
          </section>
        )}
        {s && <Changes s={s} />}
        {!s && st.unsupported && <p className="sp-note">This server has no summary yet; only the settings' own problems are listed.</p>}
        {s?.later && <p className="sp-later">{s.later}</p>}
      </div>
      <div className="sp-foot"><Buttons g={g} a={a} noise={showNoiseCheck(ctx.draft)} runs={setCount(ctx.draft, ctx.shown)} send={sendGate(ctx.draft, hold)} checking={!hold && (!s || st.wait != null) && !st.unsupported} to={to} /></div>
    </div>
  )
}

/**
 * The phone's summary (and a narrow desktop's): the bar, or while the sheet is open the sheet alone, so only one Start is
 * drawn. The sheet is a modal dialog; closing it puts the focus back on the bar's button.
 */
export function PhoneSummary({ st, a, open, onOpen, onClose, onPart }: { st: SummaryState; a: Actions; open: boolean; onOpen: () => void; onClose: () => void; onPart?: OnPart }) {
  const barBtn = useRef<HTMLButtonElement>(null)
  const wasOpen = useRef(open)
  // a part asked for from the sheet: gone to once the sheet has closed (while it is open the page behind it is inert and
  // its card could not take the focus), in place of the focus going back to the bar
  const part = useRef<[SectionId, string | undefined] | null>(null)
  const toPart = useRef(onPart)
  toPart.current = onPart
  useEffect(() => {
    if (wasOpen.current && !open) {
      const to = part.current
      part.current = null
      if (to && toPart.current) toPart.current(to[0], to[1])
      else barBtn.current?.focus()
    }
    wasOpen.current = open
  }, [open])
  if (!open) return <SummaryBar st={st} a={a} onOpen={onOpen} btn={barBtn} />
  return <Sheet st={st} a={a} onClose={onClose} onPart={onPart ? (id, key) => { part.current = [id, key]; onClose() } : undefined} />
}

function Sheet({ st, a, onClose, onPart }: { st: SummaryState; a: Actions; onClose: () => void; onPart?: OnPart }) {
  const box = useRef<HTMLDivElement>(null)
  useModal(box, onClose)
  return (
    <div className="tp-sheet" role="dialog" aria-modal="true" aria-label="Summary" ref={box}>
      <div className="tp-sheet__head">
        <h2 className="tp-sheet__t">Your run</h2>
        <button type="button" className="rz-iconbtn" aria-label="Close the summary" title="Close the summary" onClick={onClose}><I.X className="rz-icon" aria-hidden /></button>
      </div>
      <SummaryPanel st={st} a={a} onPart={onPart} />
    </div>
  )
}

/** The bar above the bottom bar: the first issue or "Ready", and Start. */
export function SummaryBar({ st, a, onOpen, btn }: { st: SummaryState; a: Actions; onOpen: () => void; btn?: Ref<HTMLButtonElement> }) {
  const ctx = useTrain()
  const hold = holdText(ctx.unsent)
  const g = gate(st.summary, st.unsupported, ctx.draft.issues, hold ?? st.wait ?? null)
  // what blocks Start comes first: the hold's "Fix <setting> first", then the first issue
  // a run that can start with only notes to read says "Ready", not the first note cut short
  const notes = !hold && g.startCan && g.issues.length > 0 && g.issues.every((i) => i.level === 'info')
  const first = hold || notes ? undefined : g.issues[0]
  const text = hold ?? (first ? first.message : g.startCan ? 'Ready' : shownWhy(g.startWhy, g.queueCan).text)
  const Icon = hold ? I.Warn : first ? LEVEL_ICON[first.level] : g.startCan ? I.Check : I.Info
  const rest = hold ? g.issues.length : g.issues.length - 1
  const more = notes ? (g.issues.length === 1 ? 'and 1 note' : `and ${g.issues.length} notes`) : rest > 0 ? `and ${rest} more` : ''
  const level = hold ? 'warning' : first?.level
  return (
    <div className="tp-bar">
      <button ref={btn} type="button" className={`tp-bar__txt${level ? ` tp-bar__txt--${level}` : ''}`} onClick={onOpen} aria-label={`Open the summary: ${text}${more ? ` ${more}` : ''}`}>
        <Icon className="rz-icon" aria-hidden />
        <span className="tp-bar__line">{text}</span>
        {more && <span className="tp-bar__more">{more}</span>}
        <I.ChevronUp className="rz-icon" aria-hidden />
      </button>
      <button type="button" className="rz-btn rz-btn--primary rz-btn--lg tp-bar__start" disabled={!g.startCan} aria-disabled={a.busy != null || undefined} onClick={a.start}>
        <I.Play className="rz-icon" aria-hidden />{a.busy === 'start' ? 'Starting' : runsText('Start', setCount(ctx.draft, ctx.shown))}
      </button>
    </div>
  )
}
