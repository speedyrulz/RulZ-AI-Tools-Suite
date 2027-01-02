// The helper beside the picture (docs/helper.md): its button, its head and which of its two sides is shown. In a narrow window it lies
// over the settings, and what runs or starts a render stays in view below it.
import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Globe, MessageSquarePlus, MessageSquareText, Monitor, Network, Settings2, X } from 'lucide-react'
import { useKeptFocus } from '../hooks'
import type { State, Store } from '../store'
import { closeHelper, focusHelper } from './focus'
import { Setup } from './Setup'
import { Talk } from './Talk'
import { isReady, placeText } from './text'

export function HelperButton(props: { store: Store; s: State }): React.JSX.Element {
  const { store, s } = props
  const asks = s.app.helper.card !== null && !s.helperOpen
  return (
    <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm vu-helperbtn" data-helper-button aria-pressed={s.helperOpen} title={s.helperOpen ? 'Close the helper (Ctrl+K)' : 'Say what you want in plain words (Ctrl+K)'} onClick={() => store.showHelper(!s.helperOpen)}>
      <MessageSquareText className="rz-icon" aria-hidden />Helper
      {asks && <span className="vu-helperbtn__dot"><span className="vu-sr">, it has a question</span></span>}
    </button>
  )
}

const PLACES = { pc: Monitor, network: Network, online: Globe }

/** over: it lies over the settings. */
export function Helper(props: { store: Store; s: State; over: boolean }): React.JSX.Element {
  const { store, s, over } = props
  const { helper } = s.app
  const ready = isReady(helper)
  // Once the setup is open it stays until the person is done with it, not only until the last thing is there.
  const [changing, setChanging] = useState(!ready)
  const setup = changing || !ready
  const kept = useKeptFocus<HTMLElement>('[data-helper-focus]')
  useEffect(() => {
    if (!ready) setChanging(true)
  }, [ready])
  useEffect(() => {
    if (store.helperAsked) focusHelper()
    store.helperAsked = false
  }, [store])
  // The button that was pressed is gone with its side.
  const shown = useRef(setup)
  useEffect(() => {
    if (shown.current !== setup && (document.activeElement === document.body || kept.ref.current?.contains(document.activeElement))) focusHelper()
    shown.current = setup
  }, [setup, kept.ref])
  const Place = helper.place && PLACES[helper.place]
  return (
    <aside className="vu-helper" aria-label="Helper" {...kept}>
      <header className="vu-helper__head">
        {over && s.app.source && <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Back to the settings of the file" title="Back to the settings (Ctrl+K)" onClick={() => closeHelper(store)}><ArrowLeft className="rz-icon" aria-hidden /></button>}
        <div className="vu-grow">
          <h2>Helper</h2>
          <p className="vu-helper__place" title={helper.setup.model || undefined}>{Place && <Place className="rz-icon" aria-hidden />}<span className="vu-cut">{placeText(helper.place, helper.setup.url)}</span></p>
        </div>
        {!setup && <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="New talk" title="New talk. This one is not kept." disabled={helper.talk.length === 0} onClick={() => { void store.run(store.api.helperNew()); focusHelper() }}><MessageSquarePlus className="rz-icon" aria-hidden /></button>}
        {ready && <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Settings of the helper" aria-pressed={setup} title={setup ? 'Back to the talk' : 'Server and model'} onClick={() => setChanging(!setup)}><Settings2 className="rz-icon" aria-hidden /></button>}
        {!(over && s.app.source) && <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label="Close the helper" title="Close (Ctrl+K)" onClick={() => closeHelper(store)}><X className="rz-icon" aria-hidden /></button>}
      </header>
      {setup ? <Setup store={store} helper={helper} onDone={() => setChanging(false)} /> : <Talk key={store.drafts} store={store} s={s} helper={helper} onSetup={() => setChanging(true)} />}
    </aside>
  )
}
