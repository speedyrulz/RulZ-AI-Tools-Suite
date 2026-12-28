// The first-run guide: the look (dark or light), then four short steps. Skippable at every step; "Getting started" in Help
// opens it again. Seen once per browser (firstRunModel).
import { useRef, useState } from 'react'
import * as I from './icons'
import { closeFirstRun, lookWasChosen, LOOK_STEP, markFirstRunSeen, STEPS } from './firstRunModel'
import { GoalArt } from './GuidedArt'
import type { Theme } from './theme'
import { useModal } from './ui'

/** The three goals Guided starts with, as it draws them (its own pictures; each also says what it shows to a screen reader). */
const GOALS = [['character', 'A character or person'], ['style', 'A style'], ['object', 'An object']] as const

export function FirstRun({ theme, onTheme }: { theme: Theme; onTheme: (t: Theme) => void }) {
  const box = useRef<HTMLDivElement>(null)
  const next = useRef<HTMLButtonElement>(null)
  // the look step shows only when no look was ever chosen in this browser (the classic UI's chooser counts)
  const [withLook] = useState(() => !lookWasChosen())
  const ids = withLook ? [LOOK_STEP, ...STEPS.map((s) => s.id)] : STEPS.map((s) => s.id)
  const [at, setAt] = useState(0)
  const [pick, setPick] = useState<Theme>(theme)
  const finish = () => {
    // the look that is showing is kept (the classic UI's chooser does the same when it is dismissed)
    if (withLook) onTheme(pick)
    markFirstRunSeen()
    closeFirstRun()
  }
  useModal(box, finish)
  const id = ids[at]
  const step = STEPS.find((s) => s.id === id)
  const last = at === ids.length - 1
  const choose = (t: Theme) => {
    setPick(t)
    onTheme(t) // shown at once, so the choice is seen
  }
  return (
    <div className="rz-overlay fr-overlay">
      <div className="rz-dialog fr" role="dialog" aria-modal="true" aria-label="Getting started" ref={box}>
        <div className="rz-dialog__head">
          <div>
            <h2 className="rz-dialog__title">{id === LOOK_STEP ? 'Choose a look' : step?.title}</h2>
            <p className="rz-dialog__desc">Step {at + 1} of {ids.length}</p>
          </div>
        </div>
        <div className="rz-dialog__body fr__body">
          {id === LOOK_STEP && (
            <>
              <p className="fr__text">Dark or light. You can switch any time with the sun and moon button beside Help.</p>
              <div className="fr__looks" role="group" aria-label="Look">
                {(['dark', 'light'] as const).map((t) => (
                  <button key={t} type="button" aria-pressed={pick === t} className={`fr__look fr__look--${t}`} onClick={() => choose(t)}>
                    {t === 'dark' ? <I.Moon className="rz-icon" aria-hidden /> : <I.Sun className="rz-icon" aria-hidden />}
                    <span>{t === 'dark' ? 'Dark' : 'Light'}</span>
                  </button>
                ))}
              </div>
            </>
          )}
          {step && (
            <>
              <p className="fr__text">{step.text}</p>
              {step.id === 'views' && (
                <div className="fr__arts" role="group" aria-label="What Guided asks first: what you are making">
                  {GOALS.map(([g, name]) => (
                    <figure key={g} className="fr__goal">
                      <span className="gv-goal__pic fr__art" data-goal={g}><GoalArt goal={g} /></span>
                      <figcaption>{name}</figcaption>
                    </figure>
                  ))}
                </div>
              )}
              {step.points && (
                <ul className="fr__points">
                  {step.points.map((p) => <li key={p.name}><b>{p.name}</b> <span className="rz-muted">{p.text}</span></li>)}
                </ul>
              )}
            </>
          )}
        </div>
        <div className="rz-dialog__foot fr__foot">
          <button type="button" className="rz-btn rz-btn--ghost" onClick={finish}>Skip</button>
          <span className="grow" />
          {at > 0 && <button type="button" className="rz-btn rz-btn--secondary" onClick={() => { if (at === 1) next.current?.focus(); setAt(at - 1) }}>Back</button>}
          {/* one button for both, so the focus stays on it from step to step */}
          <button ref={next} type="button" className="rz-btn rz-btn--primary" data-autofocus onClick={last ? finish : () => setAt(at + 1)}>{last ? 'Done' : 'Next'}</button>
        </div>
      </div>
    </div>
  )
}
