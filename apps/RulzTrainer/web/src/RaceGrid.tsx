// The racer grid and the race-length line of the race editor, and the Suggest prompts button of the Guided view (parity
// release 4.105.0, slice L; docs/new-ui-contract.md, "Parity release: Suggest prompts, the racer grid and the race
// summary"). The pieces take what they need as props and write through their callers, so each is tested on its own.
import { useEffect, useId, useRef, useState } from 'react'
import * as I from './icons'
import './raceExtras.css'
import { ApiError, getJson, sendJson } from './api'
import { TickBox } from './trainCtx'
import { clampCount, holdsPrompts, needsAsk, RACERS_MAX, RACERS_MIN, suggestBody, type SummaryBody } from './raceGridModel'
import { showNote } from './trainActions'
import type { PairSpec } from './trainModel'
import { Dialog } from './ui'

export type GridMode = 'replace' | 'add'

/** "Fill a grid": how many racers and which settings differ, then rows with the base values for the person to edit. */
export function RaceGrid({ enabled, offer, specs, existing, onCreate }: {
  enabled: boolean
  offer: { name: string; keys: string[] }[]
  specs: Map<string, PairSpec>
  /** How many configurations the editor holds now (they are never dropped without asking). */
  existing: number
  onCreate: (count: number, keys: string[], mode: GridMode) => void
}) {
  const uid = useId()
  const [open, setOpen] = useState(false)
  const [count, setCount] = useState('3')
  const [picked, setPicked] = useState<string[]>([])
  const [find, setFind] = useState('')
  const [ask, setAsk] = useState(false)
  const n = clampCount(count)
  const toggle = (k: string, on: boolean) => setPicked((p) => (on ? (p.includes(k) ? p : [...p, k]) : p.filter((x) => x !== k)))
  const q = find.trim().toLowerCase()
  const label = (k: string) => specs.get(k)?.label ?? k
  const finish = (mode: GridMode) => {
    setAsk(false)
    onCreate(n, picked, mode)
    setOpen(false)
    setPicked([])
    setFind('')
  }
  const create = () => {
    if (!picked.length) return
    if (existing > 0) setAsk(true)
    else finish('replace')
  }
  return (
    <div className="rg">
      <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" data-act="grid" aria-expanded={open} disabled={!enabled || offer.length === 0} onClick={() => setOpen(!open)}>
        <I.Sparkles className="rz-icon" aria-hidden />Fill a grid
      </button>
      {open && (
        <div className="rg__panel" role="group" aria-label="Fill a grid of configurations">
          <p className="tf__hint tf__hint--open">Every racer starts from the setup on the page and changes only what you pick here. Each racer gets a field for every picked setting, filled in with the base value, for you to edit.</p>
          <div className="rg__row">
            <label className="rg__field" htmlFor={`${uid}-n`}>Racers (2 to 8)</label>
            <input id={`${uid}-n`} className="rz-input tf-in rg__n" type="number" min={RACERS_MIN} max={RACERS_MAX} step={1} value={count} onChange={(e) => setCount(e.target.value)} onBlur={() => setCount(String(n))} />
          </div>
          <div className="rg__row">
            <label className="rg__field" htmlFor={`${uid}-f`}>What differs</label>
            <input id={`${uid}-f`} className="rz-input tf-in rg__find" type="search" placeholder="Find a setting" value={find} onChange={(e) => setFind(e.target.value)} />
          </div>
          <div className="rg__groups">
            {offer.map((g) => {
              const keys = g.keys.filter((k) => !q || label(k).toLowerCase().includes(q) || k.toLowerCase().includes(q) || g.name.toLowerCase().includes(q))
              if (!keys.length) return null
              return (
                <details key={g.name} className="rg__group" open={!!q || keys.some((k) => picked.includes(k)) || undefined}>
                  <summary>{g.name}</summary>
                  <div className="rg__keys">
                    {keys.map((k) => (
                      <label key={k} className="tf-multi__row" data-grid-key={k}>
                        <TickBox on={picked.includes(k)} label={label(k)} onChange={(v) => toggle(k, v)} />
                        <span>{label(k)}</span>
                      </label>
                    ))}
                  </div>
                </details>
              )
            })}
          </div>
          <div className="rg__foot">
            <span className="rz-faint rg__count">{picked.length ? `${n} racers, ${picked.length} ${picked.length === 1 ? 'setting' : 'settings'} each` : 'Pick at least one setting.'}</span>
            <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => setOpen(false)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" data-act="grid-create" disabled={!picked.length} onClick={create}>Create the racers</button>
          </div>
        </div>
      )}
      {ask && (
        <Dialog
          title="You already have configurations"
          desc={`The editor holds ${existing} ${existing === 1 ? 'configuration' : 'configurations'}. Add the new racers after ${existing === 1 ? 'it' : 'them'}, or replace ${existing === 1 ? 'it' : 'them'} with the grid? Nothing is removed unless you replace.`}
          onClose={() => setAsk(false)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setAsk(false)}>Keep mine, no grid</button>
            <button type="button" className="rz-btn rz-btn--secondary" data-act="grid-add" onClick={() => finish('add')}>Add after mine</button>
            <button type="button" className="rz-btn rz-btn--secondary" data-act="grid-replace" onClick={() => finish('replace')}>Replace mine</button>
          </>}
        />
      )}
    </div>
  )
}

/** The classic's live line on how long the race runs: the server's text for the configurations and the race rules now. */
export function RaceLength({ body }: { body: SummaryBody }) {
  const key = JSON.stringify(body)
  const [text, setText] = useState('')
  useEffect(() => {
    let dead = false
    const t = setTimeout(() => {
      getJson<{ text?: string }>(`/api/v1/race/summary?${new URLSearchParams(Object.entries(JSON.parse(key) as Record<string, unknown>).map(([k, v]) => [k, String(v)]))}`)
        .then((r) => { if (!dead) setText(r?.text ?? '') })
        .catch(() => { if (!dead) setText('') })
    }, 250)
    return () => { dead = true; clearTimeout(t) }
  }, [key])
  if (!text) return null
  return <p className="tf__hint tf__hint--open rg__summary" role="status" data-race-summary>{text}</p>
}

/** Suggest prompts: sample prompts from the goal, trigger word and focus. Asks before replacing prompts that differ. */
export function SuggestPrompts({ goal, focus, trigger, current, disabled, onWrite }: {
  goal: unknown
  focus: unknown
  trigger: unknown
  current: unknown
  disabled?: boolean
  onWrite: (text: string) => void
}) {
  const [busy, setBusy] = useState(false)
  const [offered, setOffered] = useState<string | null>(null)
  const alive = useRef(true)
  // set again on each setup: StrictMode runs setup, cleanup, setup, and the button must stay alive after that
  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])
  // the box's text as it is now (not when the button was pressed): what was typed while waiting is asked about too
  const latest = useRef(current)
  latest.current = current
  const click = async () => {
    setBusy(true)
    try {
      const r = await sendJson<{ text: string }>('POST', '/api/v1/suggested-prompts', suggestBody(goal, focus, trigger))
      if (!alive.current) return
      if (needsAsk(latest.current, r.text)) setOffered(r.text)
      else if (holdsPrompts(latest.current)) {
        // not written again: that would make the app's own text the person's, and it would stop following the trigger word
        showNote({ tone: 'ok', message: 'The box already holds the suggested sample prompts', lines: [], lists: [] })
      } else {
        onWrite(r.text)
        showNote({ tone: 'ok', message: 'Wrote suggested sample prompts', lines: [], lists: [] })
      }
    } catch (e) {
      if (alive.current) showNote({ tone: 'error', message: e instanceof ApiError || e instanceof Error ? e.message : 'The prompts could not be suggested.', lines: [], lists: [] })
    } finally {
      if (alive.current) setBusy(false)
    }
  }
  return (
    <div className="rg rg--prompts">
      <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" data-act="suggest-prompts" disabled={disabled || busy} onClick={() => void click()}>
        <I.Lightbulb className="rz-icon" aria-hidden />Suggest prompts
      </button>
      <span className="rz-faint rg__about">Writes sample prompts that fit the goal, the trigger word and the focus.</span>
      {offered != null && (
        <Dialog
          title="Replace your sample prompts?"
          desc="The sample prompts box already has text that differs from the suggestions."
          onClose={() => setOffered(null)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setOffered(null)}>Keep mine</button>
            <button type="button" className="rz-btn rz-btn--secondary" data-act="suggest-replace" onClick={() => { const t = offered; setOffered(null); onWrite(t); showNote({ tone: 'ok', message: 'Replaced the sample prompts with suggestions', lines: [], lists: [] }) }}>Replace them</button>
          </>}
        >
          <pre className="rg__preview">{offered}</pre>
        </Dialog>
      )}
    </div>
  )
}
