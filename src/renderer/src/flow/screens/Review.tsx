// Screens 5 and 6: look at the pictures (untick what does not belong) and at the captions (correct them). The same screen
// also answers a dataset check that said "look" or "stop". What the user did is sent only by the button at the bottom.
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { offersOf } from '@shared/flow/view'
import { nextStep, type FlowRequest } from '@shared/flow/run'
import type { ItemView, RunId, RunView } from '@shared/flow/window'
import { useData, useItems, useRun } from '../data'
import { go } from '../nav'
import { beganAt, corrections, dropOldDrafts, matchOf, problemsOfItem, readDraft, reviewKey, shouldReset, writeDraft } from '../model'
import { Badge, Chip, PageHead, StatusLine } from '../ui/parts'
import * as I from '../ui/icons'
import { Loading } from './Loading'

// Kept over a closed window and a closed launcher (localStorage, not sessionStorage): the run waits as long as it takes.
const store = (): Storage | null => {
  try {
    return window.localStorage
  } catch {
    return null
  }
}

dropOldDrafts(store())

type Filter = 'all' | 'left' | 'low' | 'problems'
const LOW_MATCH = 60
const num = (n: number): string => n.toLocaleString('en-US')

/** What a step needs to be answered here: the step, which items it looks at, and whether it can be answered now. */
function target(view: RunView, step: string): { itemsOf: string | null; kind: 'review' | 'check' | null; attempt: number; editable: boolean } {
  const s = view.workflow.steps.find((x) => x.id === step)
  if (!s) return { itemsOf: null, kind: null, attempt: 0, editable: false }
  const st = view.state.steps[s.id]
  const here = nextStep(view.workflow, view.state)
  const editable = offersOf(view.workflow, view.state, view.alive).answer && here?.id === step
  return s.type === 'review'
    ? { itemsOf: s.of, kind: 'review', attempt: st.attempt, editable }
    : s.kind === 'dataset-check' ? { itemsOf: s.id, kind: 'check', attempt: st.attempt, editable } : { itemsOf: null, kind: null, attempt: 0, editable: false }
}

function Frame({ view, title, hint, children }: { view: RunView; title: string; hint: string; children: React.ReactNode }): React.JSX.Element {
  const waiting = view.shown === 'waiting-for-you' || view.shown === 'failed'
  return (
    <>
      <PageHead
        title={title}
        back={{ label: `Back to ${view.name}`, onClick: () => go({ page: 'run', id: view.id }) }}
        badge={waiting ? <Badge tone="warn" icon={<I.Warn className="rz-icon rz-icon-sm" aria-hidden />}>Waiting for you</Badge> : undefined}
      />
      <p className="fl-hint fl-hint--lead">{hint}</p>
      {children}
    </>
  )
}

function useSend(view: RunView): { busy: boolean; error: string | null; send: (r: FlowRequest, after?: () => void) => Promise<void> } {
  const { flow } = useData()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const send = async (r: FlowRequest, after?: () => void): Promise<void> => {
    setBusy(true)
    setError(null)
    const no = await flow.send(view.id, r).catch(() => 'The launcher did not answer. Try again.')
    setBusy(false)
    if (no) setError(no)
    else (after ?? (() => go({ page: 'run', id: view.id })))()
  }
  return { busy, error, send }
}

/** The number each picture is called by, by its id. (Looked up once per picture and draw: a search would add up over thousands.) */
const numbersOf = (pictures: readonly ItemView[]): ReadonlyMap<string, number> => new Map(pictures.map((p, i) => [p.id, i + 1]))

// ---------- pictures ----------

/** One picture. Drawn again only when something of its own changes: a set can have thousands. */
const Picture = memo(function Picture({ p, n, on, editable, toggle }: { p: ItemView; n: number; on: boolean; editable: boolean; toggle: (id: string) => void }): React.JSX.Element {
  const m = matchOf(p)
  return (
    <button type="button" className="rz-pic" role="checkbox" aria-checked={on} aria-label={`Picture ${n}`} aria-disabled={!editable} onClick={() => toggle(p.id)}>
      <img className="rz-pic__img" src={p.thumb} alt="" loading="lazy" decoding="async" />
      <span className="rz-pic__box">{on && <I.Check className="rz-icon" aria-hidden />}</span>
      <span className="rz-pic__cap">
        <b>{on ? `Picture ${n}` : 'Left out'}</b>
        {m !== null && <span>{m}% match</span>}
      </span>
    </button>
  )
})

export function ReviewPictures({ id, step }: { id: RunId; step: string }): React.JSX.Element {
  const run = useRun(id)
  const t = run.load.state === 'ready' ? target(run.load.data, step) : null
  const items = useItems(id, t?.itemsOf ?? null, run.load.state === 'ready' ? run.load.data : null)
  if (run.load.state !== 'ready') return <Loading load={run.load} what="this run" back />
  if (!t || t.kind !== 'review') return <Loading load={{ state: 'error', message: 'That is not a step to look at.' }} what="" back />
  if (items.load.state !== 'ready') return <Loading load={items.load} what="the pictures" back />
  return <Pictures view={run.load.data} step={step} t={t} items={items.load.data} />
}

function Pictures({ view, step, t, items }: { view: RunView; step: string; t: ReturnType<typeof target>; items: ItemView[] }): React.JSX.Element {
  const pictures = useMemo(() => items.filter((i) => i.state === 'done'), [items])
  const key = reviewKey(view.id, step, t.attempt, beganAt(view))
  const start = (): Set<string> => new Set(readDraft(store(), key).out ?? view.state.corrections[t.itemsOf ?? '']?.leaveOut ?? [])
  const [out, setOut] = useState<Set<string>>(start)
  const shownKey = useRef<string | null>(key)
  const [filter, setFilter] = useState<Filter>('all')
  const { busy, error, send } = useSend(view)
  // a refresh of the same review keeps what the user ticked; only another review starts again
  useEffect(() => {
    if (shouldReset(shownKey.current, key)) {
      shownKey.current = key
      setOut(start())
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  useEffect(() => {
    if (t.editable) writeDraft(store(), key, { out: [...out], typed: {} })
  }, [key, out, t.editable])
  const hasMatch = pictures.some((p) => matchOf(p) !== null)
  const numbers = useMemo(() => numbersOf(pictures), [pictures])
  const isLow = (p: ItemView): boolean => (matchOf(p) ?? 100) < LOW_MATCH
  const low = pictures.filter(isLow)
  const shown = pictures.filter((p) => filter === 'all' || (filter === 'left' ? out.has(p.id) : isLow(p)))
  const kept = pictures.length - pictures.filter((p) => out.has(p.id)).length
  const already = items.length - pictures.length
  const { editable } = t
  const toggle = useCallback((idd: string): void => {
    if (!editable) return
    setOut((s) => {
      const n = new Set(s)
      if (n.has(idd)) n.delete(idd)
      else n.add(idd)
      return n
    })
  }, [editable])
  const cont = (): void => {
    const c = corrections(pictures, out, {})
    void send({ request: 'continue', step, attempt: t.attempt, leaveOut: c.leaveOut, captions: {} })
  }
  return (
    <Frame view={view} title="Review the pictures" hint={t.editable ? 'Untick what does not belong. Pictures you leave out stay in their folder and are not used.' : 'This is what you looked at. Nothing here can change any more.'}>
      <div className="fl-row" role="group" aria-label="Show">
        <Chip pressed={filter === 'all'} count={pictures.length} onClick={() => setFilter('all')}>All</Chip>
        <Chip pressed={filter === 'left'} count={out.size} onClick={() => setFilter('left')}>Left out</Chip>
        {hasMatch && <Chip pressed={filter === 'low'} count={low.length} onClick={() => setFilter('low')}>Low match</Chip>}
        <span className="fl-grow" />
        {t.editable && (
          <>
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => setOut(new Set())}>Tick all</button>
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => setOut(new Set(pictures.map((p) => p.id)))}>Untick all</button>
          </>
        )}
      </div>
      {already > 0 && <p className="fl-hint">{num(already)} more {already === 1 ? 'picture was' : 'pictures were'} left out by the step itself and {already === 1 ? 'is' : 'are'} not shown.</p>}
      {shown.length === 0 && <StatusLine tone="wait">No picture matches this filter.</StatusLine>}
      <div className="rz-pics" role="group" aria-label="Pictures">
        {shown.map((p) => <Picture key={p.id} p={p} n={numbers.get(p.id) ?? 0} on={!out.has(p.id)} editable={editable} toggle={toggle} />)}
      </div>
      <div className="rz-donebar fl-foot">
        {error ? <StatusLine tone="error">{error}</StatusLine> : kept === 0 && t.editable ? (
          <StatusLine tone="warn">No picture would go on. Tick at least one.</StatusLine>
        ) : (
          <StatusLine tone="ok">{num(kept)} of {num(pictures.length)} pictures go on. Nothing is deleted.</StatusLine>
        )}
        {t.editable ? (
          <>
            <button type="button" className="rz-btn rz-btn--ghost" disabled={busy} onClick={() => void send({ request: 'stop' })}>Stop the workflow</button>
            <button type="button" className="rz-btn rz-btn--primary" disabled={busy || kept === 0} onClick={cont}><I.Check className="rz-icon" aria-hidden />Continue</button>
          </>
        ) : (
          <button type="button" className="rz-btn rz-btn--secondary" onClick={() => go({ page: 'run', id: view.id })}>Back to the run</button>
        )}
      </div>
    </Frame>
  )
}

// ---------- captions ----------

type SetTyped = React.Dispatch<React.SetStateAction<Record<string, string>>>

/** One picture with its caption. Drawn again only when something of its own changes: not at each key in another caption. */
const Caption = memo(function Caption({ p, n, gone, typed, editable, check, setTyped, toggleOut }: {
  p: ItemView
  n: number
  gone: boolean
  /** What the user typed for this picture; undefined when nothing. */
  typed: string | undefined
  editable: boolean
  check: boolean
  setTyped: SetTyped
  toggleOut: (id: string) => void
}): React.JSX.Element {
  return (
    <div className={`rz-cap${gone ? ' fl-cap--out' : ''}`}>
      <img className="rz-cap__img" src={p.thumb} alt={`Picture ${n}`} loading="lazy" decoding="async" />
      <div className="rz-cap__body">
        {problemsOfItem(p).length > 0 && (
          <div className="fl-row">{problemsOfItem(p).map((x) => <Badge key={x} tone="warn" icon={<I.Warn className="rz-icon rz-icon-sm" aria-hidden />}>{x}</Badge>)}</div>
        )}
        <label htmlFor={`cap-${p.id}`}>Picture {n}</label>
        <textarea
          id={`cap-${p.id}`} className="rz-cap__text" value={(p.captionCut ? undefined : typed) ?? p.caption ?? ''} readOnly={!editable || gone || p.captionCut}
          onChange={(e) => setTyped((s) => ({ ...s, [p.id]: e.target.value }))}
        />
        {p.captionCut && editable && <p className="fl-hint">This caption is too long to correct here: only its beginning is shown. All of it is used.</p>}
        {check && editable && (
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => toggleOut(p.id)}>
            {gone ? <><I.Undo2 className="rz-icon" aria-hidden />Put this picture back</> : <><I.X className="rz-icon" aria-hidden />Leave this picture out</>}
          </button>
        )}
      </div>
    </div>
  )
})

export function ReviewCaptions({ id, step }: { id: RunId; step: string }): React.JSX.Element {
  const run = useRun(id)
  const t = run.load.state === 'ready' ? target(run.load.data, step) : null
  const items = useItems(id, t?.itemsOf ?? null, run.load.state === 'ready' ? run.load.data : null)
  if (run.load.state !== 'ready') return <Loading load={run.load} what="this run" back />
  if (!t || !t.kind) return <Loading load={{ state: 'error', message: 'That is not a step to look at.' }} what="" back />
  if (items.load.state !== 'ready') return <Loading load={items.load} what="the captions" back />
  return <Captions view={run.load.data} step={step} t={t} items={items.load.data} />
}

function Captions({ view, step, t, items }: { view: RunView; step: string; t: ReturnType<typeof target>; items: ItemView[] }): React.JSX.Element {
  const pictures = useMemo(() => items.filter((i) => i.state === 'done'), [items])
  const key = reviewKey(view.id, step, t.attempt, beganAt(view))
  const [typed, setTyped] = useState<Record<string, string>>(() => readDraft(store(), key).typed)
  const [out, setOut] = useState<Set<string>>(() => new Set(readDraft(store(), key).out ?? []))
  const flagged = useMemo(() => pictures.filter((p) => problemsOfItem(p).length > 0), [pictures])
  const [filter, setFilter] = useState<Filter>(flagged.length > 0 ? 'problems' : 'all')
  const { busy, error, send } = useSend(view)
  const check = t.kind === 'check'
  const verdict = view.state.steps[step]?.verdict ?? null
  // what you type and leave out is kept as you go, so leaving this page loses nothing
  useEffect(() => {
    if (t.editable) writeDraft(store(), key, { out: [...out], typed })
  }, [key, typed, out, t.editable])
  const c = corrections(pictures, out, typed)
  const fixes = c.leaveOut.length + Object.keys(c.captions).length
  const shown = pictures.filter((p) => filter === 'all' || problemsOfItem(p).length > 0)
  const still = flagged.filter((p) => !out.has(p.id) && typed[p.id] === undefined).length
  const numbers = useMemo(() => numbersOf(pictures), [pictures])
  const toggleOut = useCallback((idd: string): void =>
    setOut((s) => {
      const n = new Set(s)
      if (n.has(idd)) n.delete(idd)
      else n.add(idd)
      return n
    }), [])
  const answer = (goOn: boolean): void => void send({ request: 'continue', step, attempt: t.attempt, goOn, leaveOut: c.leaveOut, captions: c.captions })
  const reviewCont = (): void => void send({ request: 'continue', step, attempt: t.attempt, leaveOut: c.leaveOut, captions: c.captions })
  const stepTitle = check ? 'Look at the check' : 'Review the captions'

  return (
    <Frame view={view} title={stepTitle} hint={t.editable ? 'Captions with a problem come first. What you type is saved as you go.' : 'This is what you looked at. Nothing here can change any more.'}>
      {check && verdict && (
        <StatusLine tone="warn">
          <b>{verdict.verdict === 'stop' ? 'The check says to stop.' : 'The check wants you to look first.'}</b>
          <ul className="fl-reasons">{verdict.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
        </StatusLine>
      )}
      <div className="fl-row" role="group" aria-label="Show">
        <Chip pressed={filter === 'problems'} count={flagged.length} onClick={() => setFilter('problems')}>With a problem</Chip>
        <Chip pressed={filter === 'all'} count={pictures.length} onClick={() => setFilter('all')}>All</Chip>
      </div>
      {shown.length === 0 && <StatusLine tone="ok">No caption has a problem.</StatusLine>}
      <div className="rz-caps">
        {shown.map((p) => (
          <Caption
            key={p.id} p={p} n={numbers.get(p.id) ?? 0} gone={out.has(p.id)} typed={typed[p.id]} editable={t.editable} check={check}
            setTyped={setTyped} toggleOut={toggleOut}
          />
        ))}
      </div>
      <div className="rz-donebar fl-foot">
        {error ? <StatusLine tone="error">{error}</StatusLine> : check ? (
          <StatusLine tone={fixes > 0 ? 'ok' : 'warn'}>
            {fixes > 0 ? `${num(fixes)} ${fixes === 1 ? 'change' : 'changes'}. The dataset is made again with them.` : verdict?.verdict === 'stop' ? 'Change captions or leave pictures out to make the dataset again.' : 'Go on as it is, or change something and make the dataset again.'}
          </StatusLine>
        ) : still > 0 ? (
          <StatusLine tone="warn">{num(still)} of {num(pictures.length)} captions still have a problem. You can go on.</StatusLine>
        ) : (
          <StatusLine tone="ok">All {num(pictures.length)} captions go on.</StatusLine>
        )}
        {!t.editable ? (
          <button type="button" className="rz-btn rz-btn--secondary" onClick={() => go({ page: 'run', id: view.id })}>Back to the run</button>
        ) : check ? (
          <>
            <button type="button" className="rz-btn rz-btn--ghost" disabled={busy} onClick={() => void send({ request: 'stop' })}>Stop the workflow</button>
            {verdict?.verdict !== 'stop' && <button type="button" className={`rz-btn ${fixes === 0 ? 'rz-btn--primary' : 'rz-btn--secondary'}`} disabled={busy || fixes > 0} onClick={() => answer(true)}><I.Check className="rz-icon" aria-hidden />Go on as it is</button>}
            <button type="button" className={`rz-btn ${fixes > 0 || verdict?.verdict === 'stop' ? 'rz-btn--primary' : 'rz-btn--secondary'}`} disabled={busy || fixes === 0} onClick={() => answer(false)}><I.RotateCcw className="rz-icon" aria-hidden />Make the dataset again</button>
          </>
        ) : (
          <>
            <button type="button" className="rz-btn rz-btn--ghost" disabled={busy} onClick={() => void send({ request: 'stop' })}>Stop the workflow</button>
            <button type="button" className="rz-btn rz-btn--primary" disabled={busy} onClick={reviewCont}><I.Check className="rz-icon" aria-hidden />Continue</button>
          </>
        )}
      </div>
    </Frame>
  )
}
