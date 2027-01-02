// The path across the top of the Guided view (board B1 of docs/new-ui-overhaul-plan.md): one node per step with its
// name and what it is set to now, an amber mark on a step that holds Start back, a red ring on the step in view, and the
// Start flag at the end. A node moves to its step's card; nothing here writes a setting.
import { useEffect, useState, type CSSProperties, type RefObject } from 'react'
import * as I from './icons'
import { filledDraft, pathSteps } from './trainParts'
import { useTrain } from './trainCtx'
import type { GuideCatalog } from './trainTypes'

export type StartState = 'ready' | 'blocked' | 'checking'
export const START_TEXT: Record<StartState, string> = { ready: 'Ready', blocked: 'Not ready', checking: 'Checking' }

const card = (id: string) => document.querySelector<HTMLElement>(`.gv-card[data-step="${id}"]`)

/** Move to a step's card: the focus goes to the card, which scrolls to the top of the page. */
export function goToStep(id: string): void {
  const el = card(id)
  if (!el) return
  el.focus({ preventScroll: true })
  const calm = typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
  el.scrollIntoView?.({ block: 'start', behavior: calm ? 'auto' : 'smooth' })
}

/** The step in view: the last whose card starts above a line a little under the top of the page; the last step at the very end. */
export function stepInView(ids: string[], scroller: HTMLElement | null): string {
  if (!scroller || scroller.clientHeight === 0) return ids[0]
  if (scroller.scrollTop > 0 && scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 4) return ids[ids.length - 1]
  const line = scroller.getBoundingClientRect().top + 160
  let cur = ids[0]
  for (const id of ids) {
    const el = card(id)
    if (el && el.getBoundingClientRect().top <= line) cur = id
  }
  return cur
}

export function GuidedPath({ cat, scroller, start, onStart }: {
  cat: GuideCatalog
  scroller: RefObject<HTMLElement | null>
  start: StartState
  onStart: () => void
}) {
  const { draft, layout, counts, schema } = useTrain()
  const steps = pathSteps(filledDraft(draft, schema), layout, counts ?? {}, cat)
  const ids = steps.map((s) => s.id).join(' ')
  const [cur, setCur] = useState(steps[0].id)
  useEffect(() => {
    const el = scroller.current
    if (!el) return
    let frame = 0
    const read = () => {
      frame = 0
      setCur(stepInView(ids.split(' '), el))
    }
    const later = () => {
      if (!frame) frame = requestAnimationFrame(read)
    }
    read()
    el.addEventListener('scroll', later, { passive: true })
    window.addEventListener('resize', later)
    return () => {
      if (frame) cancelAnimationFrame(frame)
      el.removeEventListener('scroll', later)
      window.removeEventListener('resize', later)
    }
  }, [ids, scroller])
  const now = steps.find((s) => s.id === cur) ?? steps[0]
  return (
    <nav className="gp" aria-label="Steps">
      <ol className="gp__list" style={{ '--gp-n': steps.length + 1 } as CSSProperties}>
        {steps.map((s) => {
          const Icon = I[s.icon]
          const on = s.id === now.id
          return (
            <li key={s.id} className="gp__step" data-node={s.id} data-state={s.state}>
              <button type="button" className="gp__btn" aria-current={on ? 'step' : undefined} onClick={() => { setCur(s.id); goToStep(s.id) }}>
                <span className={`rz-tint rz-tint--round rz-tint--${s.tint} gp__node`}>
                  <Icon className="rz-icon" aria-hidden />
                  {s.state === 'warn' && <span className="gp__flag" aria-hidden>!</span>}
                </span>
                <span className="gp__name"><span className="gp__n">{s.n}</span> {s.name}</span>
                <span className="gp__val">{s.state === 'warn' && <span className="rz-sr">Needs attention: </span>}{s.value}</span>
              </button>
            </li>
          )
        })}
        <li className="gp__step gp__step--start" data-node="start" data-state={start}>
          <button type="button" className="gp__btn" onClick={onStart}>
            <span className="rz-tint rz-tint--round gp__node"><I.Flag className="rz-icon" aria-hidden /></span>
            <span className="gp__name">Start</span>
            <span className="gp__val">{START_TEXT[start]}</span>
          </button>
        </li>
      </ol>
      {/* a phone draws the nodes alone; this line names the step in view (a screen reader has each node's own name) */}
      <p className="gp__now" aria-hidden>Step {now.n} of {steps.length}: {now.name}{now.value ? `, ${now.value}` : ''}</p>
    </nav>
  )
}
