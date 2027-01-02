// The helper's setup: which server, whether the person agrees to an online one, its key and the model.
import { useEffect, useId, useState } from 'react'
import { Check, Globe, LoaderCircle } from 'lucide-react'
import type { HelperState } from '@shared/helper'
import type { Answer, Api } from '@shared/types'
import type { Store } from '../store'
import { Options, Status, Switch } from '../ui/parts'
import { hostOf, isReady, mustAgree, originOf, SERVERS } from './text'

/** An online server can have hundreds of models. */
const MOST_SHOWN = 40

type Ask = (call: (api: Api) => Promise<Answer>) => Promise<boolean>

/** Runs a call and keeps the sentence of one that did not work beside what it was about. */
function useAsk(store: Store): { problem: string | null; ask: Ask } {
  const [problem, setProblem] = useState<string | null>(null)
  const ask: Ask = async (call) => {
    setProblem(null)
    const message = await store.askHelper(call)
    setProblem(message)
    return message === null
  }
  return { problem, ask }
}

const Problem = (props: { text: string | null }): React.JSX.Element | null => (props.text === null ? null : <Status tone="error" role="alert">{props.text}</Status>)

function Address(props: { store: Store; url: string }): React.JSX.Element {
  const { store, url } = props
  const id = useId()
  const [draft, setDraft] = useState(url)
  const { problem, ask } = useAsk(store)
  useEffect(() => setDraft(url), [url])
  const save = (): void => {
    const next = draft.trim()
    if (next !== '' && next !== url) void ask((api) => api.helperSetup({ url: next }))
  }
  return (
    <div className="vu-field">
      <label className="vu-field__label" htmlFor={id}>Address</label>
      <input
        id={id} className="rz-input" type="text" spellCheck={false} autoComplete="off" placeholder="http://127.0.0.1:1234/v1" value={draft} aria-describedby={`${id}-h`}
        onChange={(e) => setDraft(e.target.value)} onBlur={save} onKeyDown={(e) => { if (e.key === 'Enter') save() }}
      />
      <p className="vu-hint" id={`${id}-h`}>It mostly ends with /v1. Another address needs its own model, key and agreement.</p>
      <Problem text={problem} />
    </div>
  )
}

function Agreement(props: { store: Store; url: string }): React.JSX.Element {
  const { store, url } = props
  const { problem, ask } = useAsk(store)
  const host = hostOf(url)
  return (
    <section className="vu-agree" aria-labelledby="vu-agree-h">
      <h3 id="vu-agree-h"><Globe className="rz-icon" aria-hidden />{host} is online</h3>
      <p>What you write leaves this PC, and {host} can read it. What happens to it there is up to that server.</p>
      <h4>This is sent</h4>
      <ul className="vu-list">
        <li>The words of the talk</li>
        <li>What the app was told to do and what it answered</li>
        <li>The setup of the open file: its size and length, settings, shots, boxes with their names and words, also those you took from someone remembered, and whether they have a photo, Real skin, the words for TaoMate and how many photos it has</li>
        <li>When the model asks for it: where faces are in the picture, whether the engine and its models are ready, how a render is doing or why it failed, and date, mode, size and length of results</li>
      </ul>
      <h4>This is never sent</h4>
      <ul className="vu-list">
        <li>Pictures, sound and photos</li>
        <li>Names of files, folders and paths</li>
        <li>The list of remembered people and things, the log and keys of other servers</li>
      </ul>
      <p>This counts for {host} only. Another online server asks again.</p>
      <button type="button" className="rz-btn rz-btn--primary vu-start" onClick={() => void ask((api) => api.helperAgree(originOf(url)))}>Agree and use it</button>
      <Problem text={problem} />
    </section>
  )
}

/** The key goes to main and is gone from here at once. Nothing in the window can show it again. After the agreement the keyboard goes
 *  on here. */
function Key(props: { store: Store; host: string; hasKey: boolean }): React.JSX.Element {
  const { store, host, hasKey } = props
  const id = useId()
  const [draft, setDraft] = useState('')
  const { problem, ask } = useAsk(store)
  const save = async (): Promise<void> => {
    const key = draft.trim()
    if (key === '') return
    setDraft('')
    await ask((api) => api.helperKey(key))
  }
  return (
    <div className="vu-field">
      <label className="vu-field__label" htmlFor={id}>Key for {host}</label>
      <div className="vu-helper__line">
        <input
          id={id} data-helper-focus className="rz-input" type="password" autoComplete="off" spellCheck={false} value={draft} placeholder={hasKey ? 'Type another key to replace it' : ''} aria-describedby={`${id}-h`}
          onChange={(e) => setDraft(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') void save() }}
        />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={draft.trim() === ''} onClick={() => void save()}>Save the key</button>
      </div>
      <p className="vu-hint" id={`${id}-h`}>{hasKey ? 'A key is saved.' : 'You get it on the website of the server.'} It is kept encrypted on this PC, goes only to {host} and is never shown again.</p>
      {hasKey && <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm vu-start" onClick={() => void ask((api) => api.helperKey(null))}>Forget the key</button>}
      <Problem text={problem} />
    </div>
  )
}

function Model(props: { store: Store; helper: HelperState; draft: string; onDraft(text: string): void; onEnter(): void; problem: string | null }): React.JSX.Element {
  const { store, helper: { setup, place, models, looking }, draft, onDraft, onEnter, problem } = props
  const id = useId()
  const look = useAsk(store)
  // While a name is typed the list shows what fits. The name of the chosen one hides no other.
  const words = draft === setup.model ? [] : draft.toLowerCase().split(/\s+/).filter(Boolean)
  const fits = (models ?? []).filter((m) => words.every((w) => m.toLowerCase().includes(w)))
  return (
    <div className="vu-field">
      <label className="vu-field__label" htmlFor={id}>Model</label>
      <p className="vu-hint" id={`${id}-h`}>Choose one that can use tools, such as {setup.server === 'ollama' ? 'qwen3:8b' : setup.server === 'openrouter' ? 'Qwen3' : 'Qwen3 8B'}. Others can talk, but cannot work the app.{place !== 'online' && ' Load it with a context length of 8192 or more, or it forgets what it should do.'}</p>
      <input
        id={id} className="rz-input" type="text" spellCheck={false} autoComplete="off" placeholder="Type its name, or choose it from the list" value={draft} aria-describedby={`${id}-h`}
        onChange={(e) => onDraft(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') onEnter() }}
      />
      <Problem text={problem} />
      {models !== null && models.length > 0 && (
        <ul className="vu-models" aria-label="Models of this server">
          {fits.slice(0, MOST_SHOWN).map((m) => (
            <li key={m}>
              <button type="button" className="vu-model" aria-pressed={m === draft} onClick={() => onDraft(m)}>
                <span>{m}</span>{m === draft && <Check className="rz-icon" aria-hidden />}
              </button>
            </li>
          ))}
          {fits.length === 0 && <li className="vu-hint vu-models__note">No model of this server fits. You can still use what you typed.</li>}
          {fits.length > MOST_SHOWN && <li className="vu-hint vu-models__note">And {fits.length - MOST_SHOWN} more. Type a part of the name to find one.</li>}
        </ul>
      )}
      {models !== null && models.length === 0 && look.problem === null && <p className="vu-hint">This server has no models yet. Get one in its own program, then look again.</p>}
      {/* Not disabled: that would take the keyboard away from it. */}
      <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm vu-start" aria-disabled={looking || undefined} onClick={() => { if (!looking) void look.ask((api) => api.helperModels()) }}>
        {looking && <LoaderCircle className="rz-icon vu-spin" aria-hidden />}{looking ? 'Looking' : models === null ? 'Show its models' : 'Look again'}
      </button>
      <Problem text={look.problem} />
    </div>
  )
}

export function Setup(props: { store: Store; helper: HelperState; onDone(): void }): React.JSX.Element {
  const { store, helper, onDone } = props
  const { setup, place, hasKey } = helper
  const choose = useAsk(store)
  const finish = useAsk(store)
  const [model, setModel] = useState(setup.model)
  useEffect(() => setModel(setup.model), [setup.model, setup.url])
  const agree = mustAgree(setup, place)
  const known = setup.url !== '' && place !== null
  const name = model.trim()
  const done = async (): Promise<void> => {
    if (name === '') return
    if (name === setup.model || (await finish.ask((api) => api.helperSetup({ model: name })))) onDone()
  }
  return (
    <div className="vu-helper__scroll vu-helper__setup">
      <div className="vu-field">
        <h3 tabIndex={-1} data-helper-focus>{isReady(helper) ? 'Settings of the helper' : 'Set up the helper'}</h3>
        <p className="vu-p">You say in plain words what you want, and a language model sets it up in the app for you. The app brings no model: you choose one here, and nothing is sent before that.</p>
      </div>
      <div className="vu-field">
        <h4 id="vu-server-h">Where does the model run?</h4>
        <Options
          label="Where does the model run?" labelledBy="vu-server-h" row looks value={setup.server} onPick={(server) => { if (server !== setup.server) void choose.ask((api) => api.helperSetup({ server })) }}
          options={SERVERS.map((s) => ({ value: s.id, title: s.title, text: s.where }))}
        />
        <Problem text={choose.problem} />
      </div>
      {/* OpenRouter has only one. */}
      {setup.server !== null && setup.server !== 'openrouter' && <Address key={setup.server} store={store} url={setup.url} />}
      {setup.server !== null && known && (agree ? <Agreement store={store} url={setup.url} /> : (
        <>
          {(place === 'online' || hasKey || helper.problem?.fix === 'key') && <Key key={originOf(setup.url)} store={store} host={hostOf(setup.url)} hasKey={hasKey} />}
          <Model store={store} helper={helper} draft={model} onDraft={setModel} onEnter={() => void done()} problem={finish.problem} />
          {place !== 'online' && (
            <Switch
              label="It uses the graphics card that renders" hint="Then the two take turns: the engine gives its memory back before a question, and the helper waits while a render runs."
              on={setup.sharesCard} onChange={(sharesCard) => void choose.ask((api) => api.helperSetup({ sharesCard }))}
            />
          )}
          <button type="button" className="rz-btn rz-btn--primary vu-wide" disabled={name === ''} onClick={() => void done()}>{name === '' ? 'Choose a model first' : 'Use this model'}</button>
        </>
      ))}
    </div>
  )
}
