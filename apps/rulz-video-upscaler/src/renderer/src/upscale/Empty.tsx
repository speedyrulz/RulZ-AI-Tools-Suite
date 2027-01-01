// Before a file is open: where to drop one, and what the app makes of it.
import { FolderOpen, ImageUpscale, LoaderCircle, SquareDashed, Volume2, Wrench } from 'lucide-react'
import type { EngineState } from '@shared/types'
import { isActive } from '../lib/jobtext'
import { HelperButton } from '../helper/Helper'
import type { State, Store } from '../store'
import { Progress } from '../ui/parts'
import { Sketch } from './Sketch'
import { RunningJob } from './StartArea'

function EngineCard(props: { store: Store; engine: EngineState }): React.JSX.Element {
  const { store, engine } = props
  const installing = engine.status === 'installing'
  const step = engine.install
  return (
    <section className="rz-panelcard vu-setup" aria-labelledby="vu-setup-h">
      <span className="rz-tint rz-tint--amber"><Wrench className="rz-icon" aria-hidden /></span>
      <div className="vu-grow">
        <h2 id="vu-setup-h">{installing ? 'The engine is being installed' : engine.status === 'broken' ? 'The engine needs your attention' : 'First, set up the engine'}</h2>
        {installing ? (
          <>
            <p>{step ? `Step ${step.step} of ${step.steps}: ${step.text}` : 'You can open a file when it is finished.'}</p>
            <Progress label="Progress of the installation" share={step ? Math.max(0, step.step - 1) / step.steps : null} />
          </>
        ) : (
          <p>{engine.status === 'broken' ? (engine.problem ?? 'It is set up, but it cannot be used. The Engine page says why.') : 'The app draws new detail with a free program called WanGP. It can install its own copy, or use one you already have.'}</p>
        )}
      </div>
      <button type="button" className={`rz-btn ${installing ? 'rz-btn--secondary' : 'rz-btn--primary'}`} onClick={() => store.go('engine')}>{installing ? 'Show details' : engine.status === 'broken' ? 'See what is wrong' : 'Set up the engine'}</button>
    </section>
  )
}

export function Empty(props: { store: Store; s: State }): React.JSX.Element {
  const { store, s } = props
  const { engine, job, opening } = s.app
  const ready = engine.status === 'ready'
  return (
    <div className="vu-empty">
      <h1 className="vu-sr">RulZ Video Upscaler</h1>
      <div className="vu-empty__bar"><HelperButton store={store} s={s} /></div>
      <div className="vu-empty__in">
        {!ready && <EngineCard store={store} engine={engine} />}
        {job && isActive(job) && <section className="rz-panelcard"><RunningJob store={store} s={s} job={job} otherSource /></section>}
        <section className={`vu-drop${ready ? '' : ' is-off'}`} aria-labelledby="vu-drop-h">
          <Sketch />
          <div className="vu-drop__text">
            <h2 id="vu-drop-h">{opening ? `Opening ${opening}` : 'Drop a video or picture here'}</h2>
            <p>{ready ? 'MP4, MOV, MKV, WebM or AVI, PNG, JPG or WebP, or a project you saved. Your file is never changed.' : 'You can open files as soon as the engine is ready.'}</p>
            <button type="button" className={`rz-btn ${ready ? 'rz-btn--primary' : 'rz-btn--secondary'}`} disabled={!ready || opening !== null} onClick={() => void store.open()}>
              {opening ? <LoaderCircle className="rz-icon vu-spin" aria-hidden /> : <FolderOpen className="rz-icon" aria-hidden />}
              {opening ? 'Opening' : 'Open file'}
            </button>
          </div>
        </section>
        <ul className="vu-points">
          <li><ImageUpscale className="rz-icon" aria-hidden />Full HD or 2K, with fine detail drawn new.</li>
          <li><SquareDashed className="rz-icon" aria-hidden />Extra care for the faces and signs you box.</li>
          <li><Volume2 className="rz-icon" aria-hidden />The same length and sound as before.</li>
        </ul>
      </div>
    </div>
  )
}
