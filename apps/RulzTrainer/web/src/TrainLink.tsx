// The model link box (`transformer_link`) with its Check button, and the Civitai token box beside it
// (docs/new-ui-contract.md, "The model link and the Civitai token").
import { useEffect, useRef, useState } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { BufferedBox, valueOf, useTrain } from './trainCtx'
import { draftStore } from './trainData'
import { draftCall } from './trainActions'

const TOKEN_PATH = '/api/v1/train/civitai-token'
/** The classic note (webui.CIVITAI_REMOTE_PAGE_NOTE) for a page that runs on another machine. */
export const REMOTE_TOKEN_NOTE = "This page runs on another machine: a token saved here would sit on that machine's disk, so saving is off. Save it on the Trainer page of your own PC."

interface CheckAnswer {
  ok: boolean
  text: string
  link?: string
  applied: boolean
}

interface TokenStatus {
  set: boolean
  from: 'env' | 'saved' | null
  line: string
  local: boolean
}

interface TokenAnswer {
  message: string
  set: boolean
  from: 'env' | 'saved' | null
  line: string
}

function LinkCheck({ k, value, disabled, label, describedBy }: { k: string; value: string; disabled: boolean; label: string; describedBy?: string }) {
  const [busy, setBusy] = useState(false)
  /** What the check said, for the link it checked: it is dropped when the box holds another link. */
  const [result, setResult] = useState<{ link: string; pin: string; ok: boolean; text: string } | null>(null)
  const check = async () => {
    if (busy) return
    setBusy(true)
    setResult(null) // checking again drops the earlier text
    const asked = value.trim()
    // `applied: false` (the draft was replaced or its link changed meanwhile) shows the text only: the answer's draft is not taken
    const r = await draftCall<CheckAnswer & { draft?: unknown }>('/api/v1/draft/check-link', {}, { adopt: (d) => (d as CheckAnswer).applied === true })
    setBusy(false)
    if (r.ok) setResult({ link: asked, pin: r.data.applied && r.data.link ? r.data.link.trim() : '', ok: r.data.ok, text: r.data.text })
    else setResult({ link: asked, pin: '', ok: false, text: r.message })
  }
  // the text belongs to the link that was checked (or the pin written for it): for any other link it is only history
  const now = value.trim()
  const mine = !!result && (now === result.link || (result.pin !== '' && now === result.pin))
  const old = !!result && !mine && now !== ''
  const cut = (l: string) => (l.length > 60 ? `${l.slice(0, 60)}...` : l)
  return (
    <div className="tl">
      <div className="tl__row">
        <BufferedBox label={label} describedBy={describedBy} mono value={value} disabled={disabled} className="tl__box" onText={(t) => draftStore.set(k, t, true)} />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={disabled || busy} onClick={() => void check()}>{busy ? 'Checking...' : 'Check'}</button>
      </div>
      {result && mine && <p className={`tl__text${result.ok ? '' : ' tl__text--bad'}`} role="status" data-check={result.ok ? 'ok' : 'bad'}>{result.text}</p>}
      {result && old && <p className="tl__text tl__text--old" role="status" data-check="old">Checked {cut(result.link)}: {result.text}</p>}
      <TokenBox />
    </div>
  )
}

/** The Civitai token: a password box that is emptied as soon as it is sent, whatever the answer. The value lives only in that box. */
export function TokenBox() {
  const [status, setStatus] = useState<TokenStatus | null>(null)
  const [msg, setMsg] = useState<{ bad: boolean; text: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const box = useRef<HTMLInputElement>(null)
  useEffect(() => {
    let live = true
    getJson<TokenStatus>(TOKEN_PATH).then(
      (s) => { if (live) setStatus(s) },
      (e: unknown) => { if (live) setMsg({ bad: true, text: e instanceof ApiError ? e.message : 'The token status could not be read.' }) }
    )
    return () => { live = false }
  }, [])
  const off = !status || !status.local || busy
  const take = (a: TokenAnswer) => {
    setStatus((s) => (s ? { ...s, set: a.set, from: a.from, line: a.line } : s))
    setMsg({ bad: false, text: a.message })
  }
  const save = async () => {
    const el = box.current
    const token = el?.value ?? ''
    if (el) el.value = '' // cleared before it is sent, whatever the answer
    if (!token.trim()) return setMsg({ bad: true, text: 'Paste a Civitai token first.' })
    setBusy(true)
    try {
      take(await sendJson<TokenAnswer>('PUT', TOKEN_PATH, { token }))
    } catch (e) {
      setMsg({ bad: true, text: e instanceof ApiError ? e.message : 'The token could not be saved.' })
    }
    setBusy(false)
  }
  const remove = async () => {
    setBusy(true)
    try {
      take(await sendJson<TokenAnswer>('DELETE', TOKEN_PATH))
    } catch (e) {
      setMsg({ bad: true, text: e instanceof ApiError ? e.message : 'The saved token could not be removed.' })
    }
    setBusy(false)
  }
  return (
    <div className="tl__token">
      <div className="tl__row">
        <input ref={box} className="rz-input tf-mono tl__box" type="password" autoComplete="off" spellCheck={false} aria-label="Civitai token" placeholder="Civitai token" disabled={off} onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); void save() } }} />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={off} onClick={() => void save()}>Save</button>
        <button type="button" className="rz-btn rz-btn--secondary" disabled={off} onClick={() => void remove()}>Remove</button>
      </div>
      {status && <p className="tl__line">{status.line}</p>}
      {status && !status.local && <p className="tl__line">{REMOTE_TOKEN_NOTE}</p>}
      {msg && <p className={`tl__text${msg.bad ? ' tl__text--bad' : ''}`} role={msg.bad ? 'alert' : 'status'}>{msg.text}</p>}
    </div>
  )
}

export function LinkBox({ k, label, disabled, describedBy }: { k: string; label: string; disabled: boolean; describedBy?: string }) {
  const ctx = useTrain()
  const v = valueOf(ctx, k)
  return <LinkCheck k={k} value={typeof v === 'string' ? v : v == null ? '' : String(v)} disabled={disabled} label={label} describedBy={describedBy} />
}
