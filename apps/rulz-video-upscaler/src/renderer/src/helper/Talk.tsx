// The talk with the helper: what was said, what was done in the app, the question before a render, and the field to write in.
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'
import { Ban, Check, CircleAlert, CircleX, FolderOpen, Info, LoaderCircle, SendHorizontal, Square, Undo2 } from 'lucide-react'
import { HELPER_MOST, type HelperCard, type HelperEntry, type HelperState } from '@shared/helper'
import type { State, Store } from '../store'
import { Status } from '../ui/parts'
import { askedText, EXAMPLES, finished, newestChange } from './text'

const STEP = {
  running: { icon: LoaderCircle, cls: ' vu-spin', word: 'Working: ' },
  done: { icon: Check, cls: '', word: '' },
  refused: { icon: CircleAlert, cls: '', word: 'Not done: ' },
  declined: { icon: Ban, cls: '', word: 'You said no: ' }
}

/** What the model writes is shown as plain text: no HTML, no links. */
function Entry(props: { entry: HelperEntry; /** What the newest change offers. */ undo: 'undo' | 'undone' | null; onUndo(): void }): React.JSX.Element {
  const { entry, undo, onUndo } = props
  if (entry.kind === 'step') {
    const { icon: Icon, cls, word } = STEP[entry.state]
    return (
      <li className={`vu-step vu-step--${entry.state}`}>
        <Icon className={`rz-icon${cls}`} aria-hidden />
        <span className="vu-grow">{word && <span className="vu-sr">{word}</span>}{entry.text}</span>
        {undo === 'undo' && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" title="Take this change back (Ctrl+Z)" onClick={onUndo}><Undo2 className="rz-icon" aria-hidden />Undo</button>}
        {undo === 'undone' && <span className="vu-step__back">Taken back</span>}
      </li>
    )
  }
  if (entry.kind === 'note') {
    const Icon = entry.tone === 'error' ? CircleX : Info
    return <li className={`vu-note vu-note--${entry.tone}`}><Icon className="rz-icon" aria-hidden /><span className="vu-grow">{entry.text}</span></li>
  }
  return <li className={`vu-say vu-say--${entry.kind}`}><span className="vu-sr">{entry.kind === 'person' ? 'You: ' : 'Helper: '}</span>{entry.text}</li>
}

/** A question of the app. Its words are the app's, never the model's. */
function Card(props: { card: HelperCard; onAnswer(yes: boolean): Promise<boolean>; /** The keyboard stayed where it was. */ onUnseen(): void }): React.JSX.Element {
  const { card, onAnswer, onUnseen } = props
  const heading = useRef<HTMLHeadingElement>(null)
  // One click is one answer, also when it is a double click.
  const [answered, setAnswered] = useState(false)
  useEffect(() => {
    // On the heading and not on a button, so that a key that is pressed just now answers nothing. Who writes or works in the app is left alone.
    const at = document.activeElement
    const writing = (at as HTMLTextAreaElement | null)?.tagName === 'TEXTAREA' && (at as HTMLTextAreaElement).value !== ''
    if (!at || at === document.body || (at.closest('.vu-helper') && !writing)) heading.current?.focus()
    else onUnseen()
  }, [])
  const answer = async (yes: boolean): Promise<void> => {
    setAnswered(true)
    if (!(await onAnswer(yes))) setAnswered(false)
  }
  // Enter that is still held from before is no answer.
  const once = (e: KeyboardEvent): void => {
    if (e.key === 'Enter' && e.repeat) e.preventDefault()
  }
  return (
    <section className="vu-ask" role="group" aria-labelledby="vu-ask-h" aria-describedby="vu-ask-t" onKeyDown={once}>
      <h3 id="vu-ask-h" ref={heading} tabIndex={-1}>{card.title}</h3>
      <div id="vu-ask-t" className="vu-ask__lines">{card.lines.map((line, i) => <p key={i}>{line}</p>)}</div>
      <div className="vu-row">
        <button type="button" className="rz-btn rz-btn--primary rz-btn--sm" disabled={answered} onClick={() => void answer(true)}>{card.yes}</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={answered} onClick={() => void answer(false)}>{card.no}</button>
      </div>
    </section>
  )
}

const FIX = { setup: 'Open its settings', agree: 'Read and agree', key: 'Give the key' }

export function Talk(props: { store: Store; s: State; helper: HelperState; onSetup(): void }): React.JSX.Element {
  const { store, s, helper, onSetup } = props
  const { talk, busy, card, problem } = helper
  const source = s.app.source
  const [draft, setDraft] = useState(store.draft)
  /** The field is as the app left it. Then Ctrl+Z is for the last change and not for words. */
  const [untouched, setUntouched] = useState(store.draft === '')
  /** The card that is read out. */
  const [unseen, setUnseen] = useState<number | null>(null)
  const [refused, setRefused] = useState<string | null>(null)
  const sending = useRef(false)
  const field = useRef<HTMLTextAreaElement>(null)
  const list = useRef<HTMLDivElement>(null)
  /** The end of the talk is in view, so it scrolls along. Who reads further up stays there. */
  const atEnd = useRef(true)
  const write = (text: string): void => {
    store.draft = text
    setDraft(text)
  }

  const toEnd = (): void => {
    const el = list.current
    if (el && atEnd.current) el.scrollTop = el.scrollHeight
  }
  useLayoutEffect(toEnd, [talk, busy, card, problem, refused])
  useEffect(() => {
    if (!list.current) return
    const seen = new ResizeObserver(toEnd)
    seen.observe(list.current)
    return () => seen.disconnect()
  }, [])

  const text = draft.trim()
  const canSend = text !== '' && busy === null && problem === null && source !== null
  const ask = async (call: Parameters<Store['askHelper']>[0]): Promise<boolean> => {
    const message = await store.askHelper(call)
    setRefused(message)
    return message === null
  }
  const send = async (): Promise<void> => {
    if (!canSend || sending.current) return
    sending.current = true
    atEnd.current = true
    // It stays in the field until main took it, and what was typed meanwhile stays too.
    if (await ask((api) => api.helperSend(text))) {
      if (store.draft === draft) setUntouched(true)
      write(store.draft === draft ? '' : store.draft)
    }
    sending.current = false
  }
  const onKey = (e: KeyboardEvent): void => {
    if (e.key !== 'Enter' || e.shiftKey || e.nativeEvent.isComposing) return
    e.preventDefault()
    if (!e.repeat) void send()
  }

  const newest = newestChange(talk)
  const undo = s.outside === null ? null : s.outside === 0 ? 'undo' : s.outside < 0 ? 'undone' : null
  const last = talk.at(-1)
  const waits = (busy === 'thinking' && last?.kind !== 'helper') || (busy === 'working' && !(last?.kind === 'step' && last.state === 'running'))
  const examples = EXAMPLES[source?.info.kind ?? 'video']
  return (
    <>
      <div className="vu-helper__scroll" ref={list} tabIndex={0} role="region" aria-label="The talk" onScroll={(e) => { const el = e.currentTarget; atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24 }}>
        {source === null ? (
          <div className="vu-helper__hello">
            <h3>Open a file first</h3>
            <p className="vu-p">The helper sets up the video or picture that is open.</p>
            <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={s.app.engine.status !== 'ready' || s.app.opening !== null} onClick={() => void store.open()}><FolderOpen className="rz-icon" aria-hidden />Open file</button>
          </div>
        ) : talk.length === 0 && (
          <div className="vu-helper__hello">
            <h3>What would you like to do?</h3>
            <p className="vu-p">Say it in your own words. Each change shows here and can be taken back, and no render starts before you say yes.</p>
            <ul className="vu-examples" aria-label="Examples">
              {examples.map((x) => <li key={x}><button type="button" className="vu-example" onClick={() => { setUntouched(false); write(x); field.current?.focus() }}>{x}</button></li>)}
            </ul>
          </div>
        )}
        {talk.length > 0 && (
          <ol className="vu-talk">
            {talk.map((e) => <Entry key={e.id} entry={e} undo={e.id === newest && e.text === store.outsideSaid ? undo : null} onUndo={() => store.undo()} />)}
          </ol>
        )}
        {waits && <p className="vu-helper__busy"><LoaderCircle className="rz-icon vu-spin" aria-hidden />{busy === 'thinking' ? 'Thinking' : 'Working'}</p>}
      </div>
      <p className="vu-sr" aria-live="polite">{card && unseen === card.id ? askedText(card) : finished(helper)}</p>
      <div className="vu-helper__foot">
        {card && <Card key={card.id} card={card} onAnswer={(yes) => ask((api) => api.helperAnswer(card.id, yes))} onUnseen={() => setUnseen(card.id)} />}
        {problem && (
          <Status tone="warn" role="status">
            {problem.text}
            {problem.fix && <button type="button" className="rz-status__go" onClick={onSetup}>{FIX[problem.fix]}</button>}
          </Status>
        )}
        {refused !== null && refused !== problem?.text && <Status tone="error" role="alert">{refused}</Status>}
        <div className="vu-write">
          <textarea
            ref={field} data-helper-focus data-untouched={untouched || undefined} className="rz-input vu-write__text" rows={2} maxLength={HELPER_MOST} value={draft} aria-label="Write to the helper" aria-describedby="vu-write-h"
            placeholder={card ? 'Answer the question above first' : 'What should it do?'} onChange={(e) => { setUntouched(false); write(e.target.value) }} onKeyDown={onKey}
          />
          {/* The second click of a double click on Send would be a Stop. Two keys, because one element would turn into a disabled Send, and the
              keyboard would be lost with it. */}
          {busy !== null ? (
            <button key="stop" type="button" className="rz-btn rz-btn--secondary vu-write__go" aria-label="Stop the helper" title="Stop the helper. Changes it made stay." onClick={(e) => { if (!(e.detail > 1)) void ask((api) => api.helperStop()) }}><Square className="rz-icon" aria-hidden /></button>
          ) : (
            <button key="send" type="button" className="rz-btn rz-btn--primary vu-write__go" aria-label="Send" title="Send (Enter)" disabled={!canSend} onClick={() => { void send(); field.current?.focus() }}><SendHorizontal className="rz-icon" aria-hidden /></button>
          )}
        </div>
        <p className="vu-helper__hint" id="vu-write-h">{draft.length > HELPER_MOST * 0.9 ? `${draft.length} of ${HELPER_MOST} letters` : 'Enter sends, Shift+Enter makes a new line.'}</p>
      </div>
    </>
  )
}
