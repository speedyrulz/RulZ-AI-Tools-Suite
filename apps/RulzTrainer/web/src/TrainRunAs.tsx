// "Run as: One run / Several seeds" (docs/new-ui-contract.md, "Phase 3, release 3b"): a side value of the draft, drawn at the
// end of the Experiment section (All settings) and at the end of the Guided view. Both show the draft's one value.
import { useEffect, useId, useRef, useState } from 'react'
import * as I from './icons'
import { setRunAs } from './trainActions'
import { draftStore } from './trainData'
import { useTrain } from './trainCtx'
import { TYPED_MS } from './draftStore'

/** How many runs the list names before "and N more". */
export const RUNS_SHOWN = 8

/** The run count of a set the draft would start (2 or more), else 0: Start says "Start 3 runs" for it. */
export function setCount(draft: { run_as?: { mode?: string }; run_set?: { count?: number } } | null | undefined): number {
  const n = draft?.run_as?.mode === 'seeds' ? draft.run_set?.count ?? 0 : 0
  return n >= 2 ? n : 0
}

const LABEL = 'Run as'

export function RunAsCard() {
  const { draft } = useTrain()
  const mode = draft.run_as?.mode === 'seeds' ? 'seeds' : 'one'
  const seeds = draft.run_as?.seeds ?? ''
  const [text, setText] = useState(seeds)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const focus = useRef(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  /** The text that went to the server and was taken (the server may hold it in another spelling). */
  const sent = useRef(seeds)
  const latest = useRef({ mode, text })
  latest.current = { mode, text }
  const owner = useRef({}).current
  const id = useId()
  const alive = useRef(true)

  // the draft's seeds changed elsewhere (Undo, a loaded config, Reset): the box shows them, unless it is being typed in
  useEffect(() => {
    sent.current = seeds
    if (!focus.current) {
      setText(seeds)
      setErr(null)
    }
  }, [seeds])

  const dirty = mode === 'seeds' && text !== sent.current
  // Start and Add to queue wait while the box holds text that the server has not taken
  useEffect(() => {
    if (!dirty) return
    draftStore.hold('run_as', owner, true, LABEL)
    return () => draftStore.hold('run_as', owner, false, LABEL)
  }, [dirty, owner])

  const clearTimer = () => {
    if (timer.current != null) clearTimeout(timer.current)
    timer.current = null
  }
  const write = async (m: 'one' | 'seeds', t: string) => {
    clearTimer()
    setBusy(true)
    setErr(null)
    const r = await setRunAs(m, t)
    if (!alive.current) return
    setBusy(false)
    if (r.ok) sent.current = t
    else setErr(r.message)
  }
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
      clearTimer()
      // leaving with text that was never sent: send it (an error has nowhere to show, the summary's issues still say)
      const l = latest.current
      if (l.mode === 'seeds' && l.text !== sent.current) void setRunAs('seeds', l.text)
    }
  }, [])

  const set = draft.run_set
  const runs = mode === 'seeds' ? set?.runs ?? [] : []
  const total = Math.max(set?.count ?? 0, runs.length)
  const hintId = `${id}-hint`
  const errId = `${id}-err`
  return (
    <section className="gv-card ra" aria-label={LABEL} data-runas={mode}>
      <h3 className="gv-card__h"><I.Layers className="rz-icon" aria-hidden />{LABEL}</h3>
      <div className="gv-seg ra__seg" role="group" aria-label={LABEL}>
        {([['one', 'One run'], ['seeds', 'Several seeds']] as const).map(([m, label]) => (
          <button key={m} type="button" className="gv-seg__b" aria-pressed={mode === m} data-mode={m} disabled={busy} onClick={() => { if (mode !== m) void write(m, text) }}>
            {label}
          </button>
        ))}
      </div>
      {mode === 'seeds' ? (
        <>
          <input
            className={`rz-input tf-in tf-mono${err ? ' tf-in--bad' : ''}`}
            type="text"
            spellCheck={false}
            aria-label="Seeds"
            aria-describedby={err ? `${hintId} ${errId}` : hintId}
            aria-invalid={err ? true : undefined}
            placeholder="1-4"
            value={text}
            onFocus={() => { focus.current = true }}
            onBlur={() => {
              focus.current = false
              if (latest.current.text !== sent.current) void write('seeds', latest.current.text)
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault()
                if (text !== sent.current) void write('seeds', text)
              }
            }}
            onChange={(e) => {
              const t = e.target.value
              setText(t)
              setErr(null)
              clearTimer()
              timer.current = setTimeout(() => {
                timer.current = null
                if (latest.current.text !== sent.current) void write('seeds', latest.current.text)
              }, TYPED_MS)
            }}
          />
          <p className="gv-quiet ra__hint" id={hintId}>A range (1-4), a list (1, 3, 7), or +1 for the config's own seed plus 1. Two to sixteen seeds, each once. Empty is the config's own seed.</p>
          {err && <p className="gv-err" id={errId} role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
          {runs.length > 0 && (
            <ul className="ra__runs" aria-label="The runs">
              {runs.slice(0, RUNS_SHOWN).map((r) => (
                <li key={`${r.seed}-${r.job}`}><span>seed {r.seed}</span><I.ArrowRight className="rz-icon" aria-hidden /><code className="tf-key">{r.job}</code></li>
              ))}
              {total > RUNS_SHOWN && <li className="ra__more">and {total - RUNS_SHOWN} more</li>}
            </ul>
          )}
        </>
      ) : (
        <p className="gv-text">One run with the settings as they are. Several seeds starts the same settings once per seed.</p>
      )}
    </section>
  )
}
