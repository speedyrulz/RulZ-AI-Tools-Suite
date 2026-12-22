// Blind compare on the Compare page (phase 4, release 4b): the chooser (X = run + step, Y = run + step) and the full-screen
// blind view. The server keeps the side flip, the run names and every path; this view only sends the pair's id and your
// choice. docs/new-ui-contract.md, "Phase 4, release 4b".
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { ApiError, endQuietly, getJson, sendJson } from './api'
import {
  BlindAnswer, BlindOption, BlindPair, Choice, CHOICES, GONE_TEXT, Names, REVEAL_MS, Side, STALE_NOTE,
  blindReduce, canVote, defaultSides, doneLines, keyChoice, needsReveal, shownNames, sidesProblem, staleAnswer, startState
} from './blindModel'
import { groupInt } from './format'
import * as I from './icons'
import { Dialog, useModal } from './ui'

export interface BlindRun {
  id: string
  name: string
}

export type Started = BlindAnswer & { session: string }

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

// ---------------------------------------------------------------- the chooser

function SideRow({ tag, side, runs, options, onChange }: { tag: 'X' | 'Y'; side: Side; runs: BlindRun[]; options: Record<string, BlindOption | undefined>; onChange: (s: Side) => void }) {
  const o = options[side.run]
  const steps = o?.ok ? o.steps : []
  return (
    <fieldset className="bc-side">
      <legend>{tag}</legend>
      <label className="bc-field">
        <span>Run</span>
        <select className="rz-select" value={side.run} aria-label={`Run for ${tag}`} onChange={(e) => {
          const next = options[e.target.value]
          const keep = next?.steps.includes(side.step ?? -1) ? side.step : next ? (next.default != null && next.steps.includes(next.default) ? next.default : next.steps[next.steps.length - 1] ?? null) : null
          onChange({ run: e.target.value, step: keep })
        }}>
          {runs.map((r) => {
            const ro = options[r.id]
            return <option key={r.id} value={r.id} disabled={!ro?.ok}>{r.name}{ro && !ro.ok ? ` (${ro.note})` : ''}</option>
          })}
        </select>
      </label>
      <label className="bc-field">
        <span>Step</span>
        <select className="rz-select" value={side.step ?? ''} aria-label={`Step for ${tag}`} disabled={!steps.length} onChange={(e) => onChange({ ...side, step: Number(e.target.value) })}>
          {steps.map((s) => <option key={s} value={s}>Step {groupInt(s)}</option>)}
        </select>
      </label>
    </fieldset>
  )
}

/** Whether the dialog that asked is gone (cancelled) when its blind session has started: the session is ended, not opened. */
export function useCancelledStart(): (sessionPath: string) => boolean {
  const gone = useRef(false)
  // set again on each setup: StrictMode runs setup, cleanup, setup
  useEffect(() => {
    gone.current = false
    return () => { gone.current = true }
  }, [])
  return (sessionPath) => {
    if (gone.current) endQuietly(sessionPath)
    return gone.current
  }
}

export function BlindChooser({ runs, step, onStart, onClose }: { runs: BlindRun[]; step: number; onStart: (a: Started) => void; onClose: () => void }) {
  const [options, setOptions] = useState<Record<string, BlindOption | undefined> | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [sides, setSides] = useState<[Side, Side] | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const ids = useMemo(() => runs.map((r) => r.id), [runs])

  useEffect(() => {
    let dead = false
    getJson<{ runs: BlindOption[] }>(`/api/v1/compare/blind/options?runs=${ids.map(encodeURIComponent).join(',')}`)
      .then((d) => {
        if (dead) return
        const map: Record<string, BlindOption | undefined> = {}
        for (const o of d.runs) map[o.id] = o
        setOptions(map)
        setSides(defaultSides(ids, map, step))
      })
      .catch((e: unknown) => { if (!dead) setLoadError(msg(e)) })
    return () => { dead = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ids.join('\n')])

  const problem = options && sides ? sidesProblem(sides[0], sides[1], options) : null
  const cancelled = useCancelledStart()
  const start = async () => {
    if (!sides || busy || problem) return
    setBusy(true)
    setError(null)
    try {
      const a = await sendJson<Started>('POST', '/api/v1/compare/blind', { x: { run: sides[0].run, step: sides[0].step }, y: { run: sides[1].run, step: sides[1].step } })
      if (!cancelled(`/api/v1/compare/blind/${encodeURIComponent(a.session)}`)) onStart(a)
    } catch (e) {
      setError(msg(e))
      setBusy(false)
    }
  }

  return (
    <Dialog title="Blind compare" desc="Choose the two sides. You see pictures marked X and Y with the names hidden; the sides are shuffled for every pair."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={!sides || !!problem || busy} onClick={() => { void start() }}>Start</button>
      </>}>
      {!options && !loadError && <p className="cp-note">Looking for the kept pictures.</p>}
      {loadError && <p className="cp-err" role="alert">The runs could not be checked: {loadError}</p>}
      {options && sides && (
        <div className="bc-chooser">
          <SideRow tag="X" side={sides[0]} runs={runs} options={options} onChange={(s) => setSides([s, sides[1]])} />
          <SideRow tag="Y" side={sides[1]} runs={runs} options={options} onChange={(s) => setSides([sides[0], s])} />
          <p className="cp-hint bc-hint">One pair for every probe (kind and seed) both sides have a kept picture of. One run at two different steps works too.</p>
          {problem && <p className="bc-note" role="note">{problem}</p>}
          {error && <p className="cp-err" role="alert">{error}</p>}
        </div>
      )}
    </Dialog>
  )
}

// ---------------------------------------------------------------- the blind view

const choiceIcon = (c: Choice) => (c === 'same' ? <I.Equal className="rz-icon" aria-hidden /> : c === 'bad' ? <I.ThumbsDown className="rz-icon" aria-hidden /> : c === 'skip' ? <I.SkipForward className="rz-icon" aria-hidden /> : <I.Check className="rz-icon" aria-hidden />)

function Figure({ tag, src, label, names }: { tag: 'x' | 'y'; src: string; label: string; names: Names | null }) {
  const T = tag.toUpperCase()
  return (
    <figure className="bc-fig">
      <figcaption className="bc-tag">{T}</figcaption>
      <div className="bc-img"><img src={src} alt={`Picture ${T}: ${label}`} /></div>
      <p className="bc-name" aria-live="polite">{names ? `${T} was ${names[tag]}` : ''}</p>
    </figure>
  )
}

export function BlindView({ start, onClose, onShowVotes, onAgain }: { start: Started; onClose: () => void; onShowVotes: () => void; onAgain: () => void }) {
  const [s, dispatch] = useReducer(blindReduce, start, (a) => blindReduce(startState(), { t: 'begin', answer: a }))
  const box = useRef<HTMLElement>(null)
  const live = useRef(s)
  live.current = s
  const busy = useRef(false) // the real one-at-a-time lock: set at once, before React has drawn the disabled buttons
  const close = useRef(onClose)
  close.current = onClose
  useModal(box, () => { endRef.current(); close.current() })
  const endRef = useRef<() => void>(() => undefined)

  // The server's session and its picture tokens end with the view: on Stop and Close, when every pair is done, and
  // when the view goes away for any reason (once; best effort, the server also drops idle sessions).
  const ended = useRef(false)
  const endSession = useCallback(() => {
    if (ended.current) return
    ended.current = true
    endQuietly(`/api/v1/compare/blind/${encodeURIComponent(live.current.session)}`)
  }, [])
  endRef.current = endSession
  useEffect(() => { if (s.phase === 'done' || s.phase === 'gone') endSession() }, [s.phase, endSession])
  const alive = useRef(false)
  useEffect(() => {
    alive.current = true
    // (the end waits one tick: React's development remount runs this cleanup and the effect again at once)
    return () => { alive.current = false; setTimeout(() => { if (!alive.current) endSession() }, 0) }
  }, [endSession])
  const stop = () => { endSession(); onClose() }

  const fail = useCallback((e: unknown) => {
    if (e instanceof ApiError && e.status === 404 && e.code === 'session_gone') return dispatch({ t: 'gone' })
    if (e instanceof ApiError && e.status === 409) {
      const a = staleAnswer(e.body)
      if (a) return dispatch({ t: 'resync', answer: a, note: STALE_NOTE })
    }
    dispatch({ t: 'failed', message: msg(e) })
  }, [])

  const url = (rest: string) => `/api/v1/compare/blind/${encodeURIComponent(live.current.session)}${rest}`

  const send = useCallback(async (choice: Choice) => {
    const cur = live.current
    if (busy.current || !canVote(cur) || !cur.pair) return
    busy.current = true
    dispatch({ t: 'send' })
    try {
      const answer = await sendJson<BlindAnswer>('POST', url('/vote'), { pair: cur.pair.id, choice })
      dispatch({ t: 'voted', choice, answer })
    } catch (e) {
      fail(e)
    } finally {
      busy.current = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fail])

  // Show names on: the server marks the pair revealed first (its vote is then unblind), and only then can it be voted
  useEffect(() => {
    const id = needsReveal(s)
    if (!id || busy.current) return
    busy.current = true
    dispatch({ t: 'revealing' })
    sendJson<Names>('POST', url('/reveal'), { pair: id })
      .then((names) => dispatch({ t: 'revealed', pair: id, names }))
      .catch((e: unknown) => { dispatch({ t: 'toggle', on: false }); fail(e) })
      .finally(() => { busy.current = false })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s, fail])

  // after a vote the names show for 1.6 s, then the next pair
  useEffect(() => {
    if (s.phase !== 'after') return
    const t = setTimeout(() => dispatch({ t: 'advance' }), REVEAL_MS)
    return () => clearTimeout(t)
  }, [s.phase])

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const a = document.activeElement as (HTMLElement & { type?: string }) | null
      const c = keyChoice({ key: e.key, ctrlKey: e.ctrlKey, metaKey: e.metaKey, altKey: e.altKey, tag: a?.tagName, type: a?.type, editable: a?.isContentEditable })
      if (!c) return
      e.preventDefault()
      void send(c)
    }
    document.addEventListener('keydown', key)
    return () => document.removeEventListener('keydown', key)
  }, [send])

  // the screens without buttons that vote: focus goes to the first button, so the keys of the dialog still work
  useEffect(() => {
    if (s.phase === 'done' || s.phase === 'gone') box.current?.querySelector<HTMLElement>('[data-autofocus]')?.focus()
  }, [s.phase])

  useEffect(() => { box.current?.querySelector<HTMLElement>('[data-autofocus]')?.focus() }, [])

  const can = canVote(s)
  const names = shownNames(s)
  const pair: BlindPair | null = s.pair
  const progress = s.phase === 'done' ? 'All pairs seen' : s.phase === 'gone' ? 'Ended' : `Pair ${Math.min(s.index + 1, s.total)} of ${s.total}`

  return (
    <div className="rz-overlay bc-overlay">
      <section className="bc" role="dialog" aria-modal="true" aria-label="Blind compare" ref={box}>
        <header className="bc-head">
          <h2 className="bc-title">Blind compare</h2>
          <span className="bc-progress rz-tnum" role="status">{progress}</span>
          <span className="grow" />
          {(s.phase === 'voting' || s.phase === 'after') && (
            <button type="button" className="rz-chip" aria-pressed={s.showNames} title="Shows which run and step each picture is from. A pair whose names were shown is saved as not blind, and is not counted in your tally." onClick={() => dispatch({ t: 'toggle', on: !s.showNames })}>
              {s.showNames ? <I.Eye className="rz-icon" aria-hidden /> : <I.EyeOff className="rz-icon" aria-hidden />}Show names
            </button>
          )}
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={stop}>{s.phase === 'voting' || s.phase === 'after' ? 'Stop' : 'Close'}</button>
        </header>

        {(s.phase === 'voting' || s.phase === 'after') && pair && (
          <div className="bc-body">
            <div className="bc-pics" key={pair.id}>
              <Figure tag="x" src={pair.x_img} label={pair.label} names={names} />
              <Figure tag="y" src={pair.y_img} label={pair.label} names={names} />
            </div>
            <p className="bc-label">{pair.label}</p>
            <div className="bc-actions" role="group" aria-label="Your choice">
              {CHOICES.map((c, i) => (
                <button key={c.choice} type="button" className="rz-btn rz-btn--secondary" disabled={!can} data-autofocus={i === 0 || undefined} onClick={() => { void send(c.choice) }}>
                  {choiceIcon(c.choice)}{c.label}<kbd className="bc-kbd">{c.key}</kbd>
                </button>
              ))}
              <button type="button" className="rz-btn rz-btn--secondary" disabled={!can} onClick={() => { void send('skip') }}>
                {choiceIcon('skip')}Skip<kbd className="bc-kbd">S</kbd>
              </button>
            </div>
            <p className="cp-hint bc-hint">Keys 1 to 4 vote, S skips, Esc stops. The names stay hidden until you vote.</p>
            {s.error && <p className="cp-err" role="alert">{s.error}</p>}
            {s.note && <p className="bc-note" role="status">{s.note}</p>}
          </div>
        )}

        {s.phase === 'done' && (
          <div className="bc-body bc-done">
            <h3>That was every pair</h3>
            <ul className="bc-counts">
              {doneLines(s.counts).map((l) => <li key={l.label}><span>{l.label}</span><b className="rz-tnum">{l.n}</b></li>)}
            </ul>
            {s.note && <p className="bc-note" role="status">{s.note}</p>}
            <div className="bc-actions">
              <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onShowVotes}>See Your votes</button>
              <button type="button" className="rz-btn rz-btn--secondary" onClick={stop}>Close</button>
            </div>
          </div>
        )}

        {s.phase === 'gone' && (
          <div className="bc-body bc-done">
            <h3>This blind compare ended</h3>
            <p className="bc-note" role="alert">{GONE_TEXT}</p>
            <div className="bc-actions">
              <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onAgain}>Start again</button>
              <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Close</button>
            </div>
          </div>
        )}
      </section>
    </div>
  )
}
