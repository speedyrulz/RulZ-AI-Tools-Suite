// "Run as: One run / Several seeds" (docs/new-ui-contract.md, "Phase 3, release 3b"): a side value of the draft, drawn at the
// end of the Experiment section (All settings) and at the end of the Guided view. Both show the draft's one value.
import { useEffect, useId, useSyncExternalStore } from 'react'
import * as I from './icons'
import { runAsStore } from './runAsStore'
import { useTrain } from './trainCtx'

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
  const serverMode = draft.run_as?.mode === 'seeds' ? 'seeds' : 'one'
  const seeds = draft.run_as?.seeds ?? ''
  // the typed text, the error and the Start hold live in the store: both copies of the card (and a view switch) share them
  const st = useSyncExternalStore(runAsStore.subscribe, runAsStore.getSnapshot)
  // before the store has synced to this draft (the first render) the box shows the draft's own value
  const mine = st.id === draft.id
  const mode = mine ? st.mode : serverMode
  const text = mine ? st.text : seeds
  const err = mine ? st.error : null
  useEffect(() => { runAsStore.sync() }, [draft.id, draft.rev, serverMode, seeds])
  // leaving with text that was never sent: it is sent (the store goes on without this card)
  useEffect(() => () => runAsStore.flush(), [])
  const id = useId()
  const set = draft.run_set
  const runs = serverMode === 'seeds' ? set?.runs ?? [] : []
  const total = Math.max(set?.count ?? 0, runs.length)
  const hintId = `${id}-hint`
  const errId = `${id}-err`
  return (
    <section className="gv-card ra" aria-label={LABEL} data-runas={serverMode}>
      <h3 className="gv-card__h"><I.Layers className="rz-icon" aria-hidden />{LABEL}</h3>
      <div className="gv-seg ra__seg" role="group" aria-label={LABEL}>
        {([['one', 'One run'], ['seeds', 'Several seeds']] as const).map(([m, label]) => (
          <button key={m} type="button" className="gv-seg__b" aria-pressed={mode === m} data-mode={m} onClick={() => { if (mode !== m) runAsStore.setMode(m) }}>
            {label}
          </button>
        ))}
      </div>
      {err && mode !== 'seeds' && <p className="gv-err" role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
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
            onBlur={() => runAsStore.flush()}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault()
                runAsStore.flush()
              }
            }}
            onChange={(e) => runAsStore.type(e.target.value)}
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
