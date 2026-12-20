// "Run as: One run / Several seeds" (docs/new-ui-contract.md, "Phase 3, release 3b"): the draft's run_as, drawn at the end
// of the Experiment section (All settings) and at the end of the Guided view. Its two parts are ordinary controls on the
// settings draft's store (keys run_as_mode and run_as_seeds of PATCH /draft): the switch goes out at once, the seeds box
// 400 ms after the last key and when it loses the focus, one PATCH at a time, as every other setting. Both copies read the
// same store, so a view switch loses nothing.
import { useId } from 'react'
import * as I from './icons'
import { draftStore } from './trainData'
import { BufferedBox, useTrain } from './trainCtx'
import type { Draft } from './trainTypes'

/** How many runs the list names before "and N more". */
export const RUNS_SHOWN = 8

export const MODE_KEY = 'run_as_mode'
export const SEEDS_KEY = 'run_as_seeds'

type RunAsDraft = Pick<Draft, 'values'> & { run_as?: { mode?: string; seeds?: string }; run_set?: { count?: number } }

/** What a run_as control shows: a change that waits or is on its way, else the draft's value (its `run_as` on a server that does not serve the key). */
export function runAsShown(draft: RunAsDraft, shown: Record<string, unknown>, key: typeof MODE_KEY | typeof SEEDS_KEY): string {
  if (key in shown) return String(shown[key] ?? '')
  const v = draft.values?.[key]
  if (typeof v === 'string') return v
  return (key === MODE_KEY ? draft.run_as?.mode ?? 'one' : draft.run_as?.seeds) ?? ''
}

/**
 * The run count of a set the draft would start (2 or more), else 0: Start says "Start 3 runs" for it. The count is the
 * server's; while the switch or the box holds a change that is not answered yet, the count it gives is not known, so 0.
 */
export function setCount(draft: RunAsDraft | null | undefined, shown: Record<string, unknown> = {}): number {
  if (!draft || draft.run_as?.mode !== 'seeds') return 0
  if (MODE_KEY in shown && shown[MODE_KEY] !== 'seeds') return 0
  if (SEEDS_KEY in shown && shown[SEEDS_KEY] !== (draft.run_as.seeds ?? '')) return 0
  const n = draft.run_set?.count ?? 0
  return n >= 2 ? n : 0
}

const LABEL = 'Run as'

export function RunAsCard() {
  const ctx = useTrain()
  const { draft, shown, marks } = ctx
  const mode = runAsShown(draft, shown, MODE_KEY) === 'seeds' ? 'seeds' : 'one'
  const text = runAsShown(draft, shown, SEEDS_KEY)
  const serverMode = draft.run_as?.mode === 'seeds' ? 'seeds' : 'one'
  // the server's check of the text it holds (the parser's message): not shown while the box holds other text on its way
  const note = SEEDS_KEY in shown ? undefined : draft.fields?.[SEEDS_KEY]?.note
  const modeMarks = marks[MODE_KEY] ?? []
  const seedsMarks = marks[SEEDS_KEY] ?? []
  const id = useId()
  const set = draft.run_set
  const runs = serverMode === 'seeds' && !(SEEDS_KEY in shown) ? set?.runs ?? [] : []
  const total = Math.max(set?.count ?? 0, runs.length)
  const hintId = `${id}-hint`
  const noteId = `${id}-note`
  return (
    <section className="gv-card ra" aria-label={LABEL} data-runas={serverMode}>
      <div className="gv-card__top">
        <span className="rz-tint gv-card__i"><I.Layers className="rz-icon" aria-hidden /></span>
        <div className="gv-card__tt"><h2 className="gv-card__h">{LABEL}</h2></div>
      </div>
      <div className="gv-seg ra__seg" role="group" aria-label={LABEL}>
        {([['one', 'One run'], ['seeds', 'Several seeds']] as const).map(([m, label]) => (
          <button key={m} type="button" className="gv-seg__b" aria-pressed={mode === m} data-mode={m} onClick={() => { if (mode !== m) draftStore.set(MODE_KEY, m) }}>
            {label}
          </button>
        ))}
      </div>
      {modeMarks.map((m, i) => <p key={i} className={`tf__mark tf__mark--${m.kind}`}><I.Warn className="rz-icon" aria-hidden />{m.text}</p>)}
      {mode === 'seeds' ? (
        <>
          <BufferedBox
            label="Seeds"
            mono
            placeholder="1-4"
            value={text}
            invalid={!!note}
            describedBy={note ? `${hintId} ${noteId}` : hintId}
            onEnter={() => { void draftStore.flush() }}
            onText={(t) => draftStore.set(SEEDS_KEY, t, true)}
          />
          <p className="gv-quiet ra__hint" id={hintId}>A range (1-4), a list (1, 3, 7), or +1 for the config's own seed plus 1. Two to sixteen seeds, each once. Empty is the config's own seed.</p>
          {note && <p className="tf__note ra__note" id={noteId}><I.Info className="rz-icon" aria-hidden />{note}</p>}
          {seedsMarks.map((m, i) => <p key={i} className={`tf__mark tf__mark--${m.kind}`}><I.Warn className="rz-icon" aria-hidden />{m.text}</p>)}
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
