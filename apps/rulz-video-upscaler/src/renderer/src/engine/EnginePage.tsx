// The engine: where it comes from, whether it works, the models, the graphics card and what is kept on the disk.
import { useEffect } from 'react'
import { CircleAlert, CircleCheck, CircleX, Download, FileText, FolderSearch, MemoryStick, PackageOpen, RefreshCw, ScanSearch, Trash2, type LucideIcon } from 'lucide-react'
import type { Check, CheckStatus, EngineState, MissingModel, Settings } from '@shared/types'
import { LinkButton, FolderRow } from '../dialogs/Dialogs'
import { biggestGpu, checkLink, engineSentence, gpuText, installLabel, KEEP_CHOICES, modelsSentence } from '../lib/enginetext'
import { bytesOf, bytesText } from '../lib/format'
import { isActive } from '../lib/jobtext'
import type { State, Store } from '../store'
import { Options, Progress, Status } from '../ui/parts'

const MARKS: Record<CheckStatus, { icon: LucideIcon; word: string }> = {
  ok: { icon: CircleCheck, word: 'Good' },
  warn: { icon: CircleAlert, word: 'Worth knowing' },
  fail: { icon: CircleX, word: 'Has to be fixed' }
}

function Checks(props: { store: Store; checks: Check[] }): React.JSX.Element {
  return (
    <ul className="vu-checks">
      {props.checks.map((c) => {
        const { icon: Icon, word } = MARKS[c.status]
        const link = checkLink(c)
        return (
          <li key={c.id} className={`vu-check vu-check--${c.status}`}>
            <Icon className="rz-icon" aria-hidden />
            <span><span className="vu-sr">{word}: </span>{c.text}{link && <> <LinkButton store={props.store} link={link.link}>{link.text}</LinkButton></>}</span>
          </li>
        )
      })}
    </ul>
  )
}

function Setup(props: { store: Store; engine: EngineState; settings: Settings; blocked: boolean }): React.JSX.Element {
  const { store, engine, settings, blocked } = props
  const installing = engine.status === 'installing'
  const own = settings.engineSource === 'own'
  const label = installLabel(engine)
  const p = engine.install
  const share = p ? (p.done !== null && p.total ? p.done / p.total : null) : null
  return (
    <section className="rz-panelcard" aria-labelledby="vu-where-h">
      <h2 className="vu-card__h" id="vu-where-h">Where the engine comes from</h2>
      <Options<'app' | 'own'>
        label="Where the engine comes from" labelledBy="vu-where-h" value={settings.engineSource}
        onPick={(way) => {
          if (way === settings.engineSource) return
          void (way === 'own' ? store.pickFolder('wangp') : store.run(store.api.clearFolder('wangp')))
        }}
        options={[
          { value: 'app', title: 'Let the app install its own', icon: PackageOpen, text: 'WanGP goes into one folder, with a Python of its own. Nothing else on this PC is changed. Needs about 10\u00a0GB.', off: installing && own ? 'Not while something is being installed.' : null },
          { value: 'own', title: 'Use a WanGP I have', icon: FolderSearch, text: 'The app uses it as it is and changes nothing in it.', off: installing && !own ? 'Not while something is being installed.' : null }
        ]}
      />
      {own && <FolderRow store={store} label="Your WanGP folder" hint="The folder that has wgp.py in it." path={settings.ownWangp} kind="wangp" disabled={blocked} />}
      <FolderRow
        store={store} label={own ? 'Folder for models and kept parts' : 'Folder for the engine, the models and kept parts'}
        hint={own ? 'What your WanGP does not have goes here: up to about 43\u00a0GB of models, and the parts of your renders.' : 'Choose a fast drive with about 55\u00a0GB free: 10\u00a0GB for the engine and 43\u00a0GB for the models.'}
        path={settings.engineDir} kind="engine" disabled={blocked}
      />
      {installing && (
        <div className="vu-job" role="group" aria-label="Installation">
          <div className="vu-job__top"><h3 className="vu-job__title">{p?.text ?? 'Getting ready'}</h3>{p && <b className="vu-job__pct">Step {p.step} of {p.steps}</b>}</div>
          <Progress label="Progress of this step" share={share} />
          <p className="vu-job__line"><span>{p && p.done !== null ? bytesOf(p.done, p.total) : 'This can take a while. You can leave this page.'}</span></p>
          <button type="button" className="rz-btn rz-btn--secondary vu-start" onClick={() => void store.run(store.api.cancelInstall())}>Cancel</button>
        </div>
      )}
      {engine.outcome && !installing && <Status tone={engine.outcome.ok ? 'ok' : 'error'} role="status">{engine.outcome.message}</Status>}
      {label && (
        <button type="button" className={`rz-btn ${engine.status === 'ready' ? 'rz-btn--secondary' : 'rz-btn--primary'} vu-start`} disabled={blocked} onClick={() => void store.install()}>
          <Download className="rz-icon" aria-hidden />{label}
        </button>
      )}
    </section>
  )
}

function Missing({ model: m }: { model: MissingModel }): React.JSX.Element {
  return <li><span className="vu-cut" title={m.name}>{m.name}</span><span>{m.bytes === null ? 'size not known' : bytesText(m.bytes)}</span></li>
}

export function EnginePage(props: { store: Store; s: State }): React.JSX.Element {
  const { store, s } = props
  const { engine, settings, job } = s.app
  const sentence = engineSentence(engine)
  const models = modelsSentence(engine)
  const missing = [...engine.modelsMissing, ...(engine.hdrMissing ?? [])]
  const forTaomate = engine.taomateMissing ?? []
  const ready = engine.status === 'ready'
  const installing = engine.status === 'installing'
  const rendering = isActive(job)
  const auto = biggestGpu(engine.gpus)
  useEffect(() => {
    // Only a number on the page: when it cannot be measured, the button says so.
    void store.api.measureParts().catch(() => undefined)
  }, [store])
  return (
    <div className="vu-page">
      <div className="rz-pagehead">
        <div className="rz-pagehead__t"><h1>Engine</h1></div>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => store.showLog()}><FileText className="rz-icon" aria-hidden />Show the log</button>
      </div>
      <Status tone={sentence.tone} busy={installing} role="status">{sentence.text}</Status>
      {engine.busy && <Status tone="wait" busy role="status">{engine.busy}</Status>}
      <div className="vu-columns">
        <div className="vu-column">
          <Setup store={store} engine={engine} settings={settings} blocked={installing || rendering} />
          <section className="rz-panelcard" aria-labelledby="vu-checks-h">
            <div className="vu-section__head">
              <h2 className="vu-card__h" id="vu-checks-h">Checks</h2>
              <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={installing} onClick={() => void store.run(store.api.checkEngine())}><RefreshCw className="rz-icon" aria-hidden />Check again</button>
            </div>
            {engine.checks.length > 0 ? <Checks store={store} checks={engine.checks} /> : <p className="vu-hint">Nothing was checked yet.</p>}
          </section>
        </div>
        <div className="vu-column">
          <section className="rz-panelcard" aria-labelledby="vu-models-h">
            <h2 className="vu-card__h" id="vu-models-h">Models</h2>
            <Status tone={models.tone} busy={engine.models === 'checking'} role="status">{models.text}</Status>
            {missing.length > 0 && (
              <ul className="vu-missing" aria-label="Missing models">
                {missing.map((m) => <Missing key={m.name} model={m} />)}
              </ul>
            )}
            {forTaomate.length > 0 && (
              <>
                <h3 className="vu-field__label">Only for TaoMate</h3>
                <ul className="vu-missing" aria-label="Missing models for TaoMate">{forTaomate.map((m) => <Missing key={m.name} model={m} />)}</ul>
              </>
            )}
            <button type="button" className="rz-btn rz-btn--secondary vu-start" disabled={!ready || rendering || engine.models === 'checking'} onClick={() => void store.run(store.api.checkModels())}><ScanSearch className="rz-icon" aria-hidden />Check models</button>
          </section>
          <section className="rz-panelcard" aria-labelledby="vu-card-h">
            <h2 className="vu-card__h" id="vu-card-h">Graphics card</h2>
            {engine.gpus.length === 0 && <p className="vu-hint">No NVIDIA card was found yet. The app needs one to render.</p>}
            {engine.gpus.length === 1 && engine.gpus[0] && <p className="vu-p">{gpuText(engine.gpus[0])}, driver {engine.gpus[0].driver}</p>}
            {engine.gpus.length > 1 && (
              <div className="vu-field">
                <label className="vu-field__label" htmlFor="vu-gpu">Card to use</label>
                <select id="vu-gpu" className="rz-select" value={settings.gpu ?? ''} disabled={rendering} onChange={(e) => store.setSettings({ gpu: e.target.value || null })}>
                  <option value="">The one with the most memory{auto ? ` (${auto.name})` : ''}</option>
                  {engine.gpus.map((g) => <option key={g.uuid} value={g.uuid}>{gpuText(g)}</option>)}
                </select>
              </div>
            )}
            <div className="vu-field">
              <label className="vu-field__label" htmlFor="vu-keep">Keep the models loaded after a render</label>
              <select id="vu-keep" className="rz-select" value={settings.keepLoaded} onChange={(e) => store.setSettings({ keepLoaded: Number(e.target.value) as Settings['keepLoaded'] })}>
                {KEEP_CHOICES.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
              </select>
              <p className="vu-hint">The next render starts sooner, but other programs have less graphics memory in the meantime.</p>
            </div>
            <button type="button" className="rz-btn rz-btn--secondary vu-start" disabled={!engine.held || rendering} title={engine.held ? undefined : 'The engine holds no graphics memory now'} onClick={() => void store.run(store.api.releaseMemory())}><MemoryStick className="rz-icon" aria-hidden />Give graphics memory back</button>
          </section>
          <section className="rz-panelcard" aria-labelledby="vu-parts-h">
            <h2 className="vu-card__h" id="vu-parts-h">Kept parts</h2>
            <p className="vu-p">{engine.partsBytes === null ? 'Finished shots and boxes are kept, so starting again only renders what changed.' : engine.partsBytes === 0 ? 'Nothing is kept right now. Finished shots and boxes will be, so starting again only renders what changed.' : `${bytesText(engine.partsBytes)} of finished shots and boxes are kept, so starting again only renders what changed.`}</p>
            <button type="button" className="rz-btn rz-btn--secondary vu-start" disabled={rendering || engine.partsBytes === 0} onClick={() => store.openDialog({ kind: 'clear' })}><Trash2 className="rz-icon" aria-hidden />Remove them</button>
          </section>
        </div>
      </div>
    </div>
  )
}
