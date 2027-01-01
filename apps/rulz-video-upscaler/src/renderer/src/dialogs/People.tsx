// The remembered people and things: the question before one is kept, the list in the settings, and forgetting.
import { useState } from 'react'
import type { Known } from '@shared/types'
import { isActive } from '../lib/jobtext'
import { labelOf, nameToRemember, sameName } from '../lib/known'
import type { State, Store } from '../store'
import { Dialog } from '../ui/modal'
import { Segments, Status } from '../ui/parts'

const NOT_NOW = 'A render is running. This works when it is finished.'

export function RememberDialog(props: { store: Store; known: Known[]; given: Pick<Known, 'name' | 'text' | 'photo'> }): React.JSX.Element {
  const { store, known, given } = props
  const [name, setName] = useState(() => nameToRemember(given.name))
  const [kind, setKind] = useState<Known['kind']>('person')
  const [agreed, setAgreed] = useState(false)
  const [busy, setBusy] = useState(false)
  const asks = kind === 'person' && given.photo !== null
  const same = name.trim() === '' ? [] : sameName(known, name)
  const off = busy || name.trim() === '' || (asks && !agreed)
  const keep = (replace: string | null): void => {
    setBusy(true)
    void store.remember({ ...given, kind, name }, asks && agreed, replace).finally(() => setBusy(false))
  }
  const close = (): void => store.openDialog(null)
  return (
    <Dialog
      id="vu-remember" title="Remember it for other videos" onClose={close}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" onClick={close}>Cancel</button>
          {same.length === 1 && <button type="button" className="rz-btn rz-btn--secondary" disabled={off} onClick={() => keep(same[0]!.id)}>Replace it</button>}
          <button type="button" className="rz-btn rz-btn--primary" disabled={off} onClick={() => keep(null)}>{same.length === 0 ? 'Remember' : same.length === 1 ? 'Keep both' : 'Keep all'}</button>
        </>
      }
    >
      <div className="vu-known">
        {given.photo && <img src={given.photo.url} alt="" />}
        <p className="vu-known__text">{given.text || 'No words, only the photo.'}</p>
      </div>
      <div className="vu-field">
        <label className="vu-field__label" htmlFor="vu-remember-name">Name</label>
        <input id="vu-remember-name" className="rz-input" type="text" maxLength={60} value={name} spellCheck={false} data-autofocus onChange={(e) => setName(e.target.value)} />
      </div>
      <Segments<Known['kind']> label="What it is" value={kind} onPick={setKind} options={[{ value: 'person', label: 'A person' }, { value: 'thing', label: 'A thing' }]} />
      {asks && (
        <label className="vu-choice">
          <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
          <span>This person agreed that I use their picture.</span>
        </label>
      )}
      <div role="status">
        {same.length > 0 && <Status tone="warn">{same.length === 1 ? 'You already have an entry with this name.' : `You already have ${same.length} entries with this name. To replace one, forget it in Settings.`}</Status>}
      </div>
      <p className="vu-p">It is kept only on this PC, in the app's data folder. Everyone who uses your Windows account can open it there.</p>
    </Dialog>
  )
}

/** The part of the settings. */
export function KnownList(props: { store: Store; known: Known[] }): React.JSX.Element {
  const { store, known } = props
  return (
    <section className="vu-set">
      <h3 className="vu-field__label">Remembered people and things</h3>
      {known.length === 0 ? <p className="vu-hint">Nothing yet. Choose a box and press Remember it for other videos.</p> : (
        <ul className="vu-knowns">
          {known.map((k) => {
            const label = labelOf(known, k)
            return (
              <li key={k.id} className="vu-known">
                {k.photo ? <img src={k.photo.url} alt="" loading="lazy" /> : <span className="vu-known__none" aria-hidden />}
                <span className="vu-known__text"><b>{label}</b><span className="vu-hint">{k.kind === 'person' ? 'Person' : 'Thing'}{k.photo ? '' : ', no photo'}</span></span>
                <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" aria-label={`Forget ${label}`} onClick={() => store.openDialog({ kind: 'forget', id: k.id })}>Forget</button>
              </li>
            )
          })}
        </ul>
      )}
      <p className="vu-hint">You can also remove these, every photo in the app and what you set up for your videos, all at once.</p>
      <button type="button" className="rz-btn rz-btn--danger rz-btn--sm" onClick={() => store.openDialog({ kind: 'forget-all' })}>Remove everything</button>
    </section>
  )
}

export function ForgetDialog(props: { store: Store; s: State; id: string }): React.JSX.Element | null {
  const { store, s, id } = props
  const [everywhere, setEverywhere] = useState(false)
  const [busy, setBusy] = useState(false)
  const entry = s.app.known.find((k) => k.id === id)
  if (!entry) return null
  const rendering = everywhere && isActive(s.app.job)
  const close = (): void => store.openDialog({ kind: 'settings' })
  return (
    <Dialog
      id="vu-forget" title={`Forget ${labelOf(s.app.known, entry)}?`} onClose={close}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={close}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--danger" disabled={busy || rendering} onClick={() => { setBusy(true); void store.forget(id, everywhere) }}>Forget</button>
        </>
      }
    >
      {entry.photo ? (
        <>
          <p className="vu-p">The entry goes away. Its photo is deleted when you close the app, unless a video or another entry still uses it.</p>
          <label className="vu-choice">
            <input type="checkbox" checked={everywhere} onChange={(e) => setEverywhere(e.target.checked)} />
            <span>Also take the photo out of my videos</span>
          </label>
          {everywhere && <p className="vu-hint">Then the photo is deleted at once, unless another entry uses it, and Undo does not bring it back. Finished videos stay as they are.</p>}
          {rendering && <Status tone="warn">{NOT_NOW}</Status>}
        </>
      ) : <p className="vu-p">The entry goes away. What you set up for your videos stays as it is.</p>}
    </Dialog>
  )
}

export function ForgetAllDialog(props: { store: Store; s: State }): React.JSX.Element {
  const { store, s } = props
  const [busy, setBusy] = useState(false)
  const rendering = isActive(s.app.job)
  const close = (): void => store.openDialog({ kind: 'settings' })
  return (
    <Dialog
      id="vu-forget-all" title="Remove everything?" onClose={close}
      foot={
        <>
          <button type="button" className="rz-btn rz-btn--ghost" data-autofocus onClick={close}>Cancel</button>
          <button type="button" className="rz-btn rz-btn--danger" disabled={busy || rendering} onClick={() => { setBusy(true); void store.forgetEverything() }}>Remove everything</button>
        </>
      }
    >
      <p className="vu-p">This deletes the remembered people and things, every photo the app keeps, and what you set up for every video. The names of your boxes also go from the list of results, and the talk with the helper is cleared. It cannot be undone.</p>
      <p className="vu-p">Your own photos and videos, the results and your project files stay. Finished parts stay too, and they can show faces. You can remove them on the Engine page.</p>
      {rendering && <Status tone="warn">{NOT_NOW}</Status>}
    </Dialog>
  )
}
