// Send to vast.ai from the Train page: pick a target (an instance you have, or rent one that fits), read the preview
// (uploads, model sources, datasets, notes, blockers, cost, after-run), confirm, send, watch the steps.
// A dialog on a desktop, a full-width sheet on a phone. docs/new-ui-contract-p6-send.md.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError } from './api'
import { draftStore } from './trainData'
import { holdText } from './trainModel'
import { Dialog, CheckBox } from './ui'
import { errorText, fitBadge, LOCAL_REASON, orderOffers, offerFacts, offerTitle, perHour, usd, rentLockAfter, RENT_SENDING, type Offer } from './gpusModel'
import { SETTINGS_HREF } from './route'
import { getRentLock, searchOffers, setRentLock, useRentLock } from './useGpus'
import {
  bucketCheckText, bucketValid, hfSignInNote, type HfState,
  blockerPlace, blockerText, chooseOfferGate, clampIdle, isRentTarget, timerLine, fmtBytes, initialChoice, instanceGate, instanceNote, instanceTitle, isFinalResult, postSend, rentGateForSend, sendBlocked,
  sendCalls, sendResult, sendRoute, type InstancePreviewTarget, type SendChoice, type SendPreview, type SendResult, type SendTarget, type SendTargets
} from './sendModel'
import { SendCard } from './SendProgress'
import { useSends } from './useSends'

const errText = (e: unknown): string => (e instanceof Error && e.message ? e.message : 'The request failed')

type Stage = 'target' | 'preview' | 'sent'

/** The draft the server holds, once every edit of the page is in it. Throws the words to show when one is not. */
export async function draftRef(): Promise<{ id: string; rev: number } | null> {
  const hold = holdText(draftStore.getSnapshot().unsent)
  if (hold) throw new Error(`${hold}: an edit on the Train page is not saved yet.`)
  // what was typed on the page goes first; when a change could not be sent the saved rows are older than the page
  if (!(await draftStore.settle())) throw new Error('A change of yours could not be sent, so nothing was previewed. Look at the setting on the Train page, then try again.')
  const hold2 = holdText(draftStore.getSnapshot().unsent)
  if (hold2) throw new Error(`${hold2}: an edit on the Train page is not saved yet.`)
  if (!draftStore.current()) await draftStore.load()
  const d = draftStore.current()
  return d ? { id: d.id, rev: d.rev } : null
}

export function SendDialog({ onClose }: { onClose: () => void }) {
  const [stage, setStage] = useState<Stage>('target')
  const [targets, setTargets] = useState<SendTargets | null>(null)
  const [error, setError] = useState('')
  const [offers, setOffers] = useState<{ list: Offer[]; loading: boolean; error: string; shown: boolean }>({ list: [], loading: false, error: '', shown: false })
  const [pick, setPick] = useState<SendTarget | null>(null)
  const [preview, setPreview] = useState<SendPreview | null>(null)
  const [choice, setChoice] = useState<SendChoice | null>(null)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<SendResult | null>(null)
  const lock = useRentLock()
  const local = targets?.local ?? false

  useEffect(() => {
    let dead = false
    sendCalls.targets().then((t) => { if (!dead) setTargets(t) }, (e: unknown) => { if (!dead) setError(errText(e)) })
    return () => { dead = true }
  }, [])


  /** `told`: why the plan is read again (the send was refused because it changed): it stays shown over the new plan. */
  const loadPreview = async (t: SendTarget, told = '') => {
    setBusy(true)
    setError(told)
    setResult(null)
    try {
      const d = await draftRef()
      if (!d) throw new Error('The settings are not loaded yet. Open the Train page once, then try again.')
      const p = await sendCalls.preview(d.id, d.rev, t)
      setPick(t)
      setPreview(p)
      setChoice(initialChoice(p))
      setStage('preview')
    } catch (e) {
      // 409 seeds / changed / search_again, 400 invalid, 404 instance: the server's text says what to fix
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }

  const findOffers = async () => {
    setOffers((o) => ({ ...o, loading: true, error: '', shown: true }))
    try {
      const a = await searchOffers({ mode: 'fit', limit: 20 })
      setOffers({ list: orderOffers(a.offers), loading: false, error: '', shown: true })
    } catch (e) {
      setOffers({ list: [], loading: false, error: errText(e), shown: true })
    }
  }

  const send = async () => {
    if (!preview || !choice) return
    const kind = sendRoute(preview).kind
    setBusy(true)
    setError('')
    if (kind === 'rent') setRentLock(RENT_SENDING)
    const r = await postSend(preview, choice)
    const res = sendResult(r)
    if (kind === 'rent') setRentLock(res.kind === 'sent' ? null : rentLockAfter(r.outcome, (r.error as ApiError | null)?.code ?? ''))
    setBusy(false)
    setResult(res)
    if (isFinalResult(res)) setStage('sent')
    else if (res.kind === 'changed' && pick) void loadPreview(pick, res.text)
  }

  const blocked = preview && choice ? sendBlocked(preview, choice, local, getRentLock()) : ''
  const title = stage === 'target' ? 'Send to vast.ai' : stage === 'preview' ? `Send ${preview?.job ?? ''} to vast.ai` : 'Send started'
  return (
    <Dialog
      title={title}
      desc={stage === 'target' ? 'Run the settings on this Train page on a vast.ai instance.' : stage === 'preview' ? 'Nothing is sent, rented or started until you press Send.' : undefined}
      onClose={onClose}
      foot={stage === 'preview' ? (
        <>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { setStage('target'); setResult(null); setError('') }}>Back</button>
          <button type="button" className="rz-btn rz-btn--primary" data-autofocus disabled={busy || !!blocked} title={blocked || undefined} onClick={send}><I.Send className="rz-icon" aria-hidden />Send</button>
        </>
      ) : (
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>{stage === 'sent' ? 'Close' : 'Cancel'}</button>
      )}
    >
      <div className="sd sd-dlg">
        {error && <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        {stage === 'target' && (
          <TargetStage targets={targets} offers={offers} lock={lock} busy={busy} onInstance={(id) => loadPreview({ kind: 'instance', id })} onFind={findOffers} onOffer={(o) => loadPreview({ kind: 'rent', offer_id: o.id, ...(o.type === 'bid' && o.min_bid != null ? { bid: o.min_bid } : {}) })} />
        )}
        {stage === 'preview' && preview && choice && (
          <PreviewStage p={preview} c={choice} onChange={setChoice} blocked={blocked} result={result} local={local} />
        )}
        {stage === 'sent' && result && <SentStage result={result} local={local} />}
      </div>
    </Dialog>
  )
}

function TargetStage(props: {
  targets: SendTargets | null; offers: { list: Offer[]; loading: boolean; error: string; shown: boolean }; lock: string | null; busy: boolean
  onInstance: (id: number) => void; onFind: () => void; onOffer: (o: Offer) => void
}) {
  const t = props.targets
  if (!t) return <p className="rz-faint" role="status">Looking at your instances.</p>
  const rg = rentGateForSend(t, t.local, props.lock)
  return (
    <div className="sd-targets">
      <h3 className="sd-h">Your instances</h3>
      {t.instances.length === 0 && <p className="rz-faint">You have no instance right now.</p>}
      <ul className="sd-list">
        {t.instances.map((i) => {
          const g = instanceGate(i, t.local)
          return (
            <li key={i.id} className="sd-inst" data-instance={i.id}>
              <span className="sd-inst__main">
                <b>{instanceTitle(i)}</b>
                <span className="rz-faint sd-small">{instanceNote(i)}{i.dph_total != null ? ` · ${perHour(i.dph_total)}` : ''}</span>
                {g.disabled && <span className="sd-why">{g.reason}</span>}
              </span>
              <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={g.disabled || props.busy} title={g.reason || undefined} onClick={() => props.onInstance(i.id)}>{i.needs_start ? 'Start and send' : 'Send here'}</button>
            </li>
          )
        })}
      </ul>
      <h3 className="sd-h">Rent one that fits</h3>
      <div className="sd-rent">
        <button type="button" className="rz-btn rz-btn--secondary" disabled={rg.disabled || props.offers.loading} title={rg.reason || undefined} onClick={props.onFind}>
          <I.Search className="rz-icon" aria-hidden />{props.offers.shown ? 'Search again' : 'Find offers that fit this run'}
        </button>
        {rg.disabled && <span className="sd-why">{rg.reason}</span>}
      </div>
      {props.offers.loading && <p className="rz-faint" role="status">Searching vast.ai ...</p>}
      {props.offers.error && <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{props.offers.error}</p>}
      {props.offers.shown && !props.offers.loading && !props.offers.error && props.offers.list.length === 0 && <p className="rz-faint">No offer fits this run with your saved search.</p>}
      <ul className="sd-list">
        {props.offers.list.map((o) => {
          const g = chooseOfferGate(o, t.local, props.lock)
          const fit = fitBadge(o)
          return (
            <li key={o.id} className="sd-inst" data-offer={o.id}>
              <span className="sd-inst__main">
                <b>{offerTitle(o)}</b>
                {fit && <span className={`rz-badge rz-badge--sm${fit.tone === 'ok' ? ' rz-badge--ok' : fit.tone === 'warn' ? ' rz-badge--warn' : ''}`}>{fit.label}</span>}
                {o.recommended && <span className="rz-badge rz-badge--sm rz-badge--accent">Recommended</span>}
                {o.favorite && <span className="rz-badge rz-badge--sm">Favorite</span>}
                <span className="rz-faint sd-small">{offerFacts(o).join(' · ')}</span>
                {g.disabled && <span className="sd-why">{g.reason}</span>}
              </span>
              <span className="sd-inst__side"><b>{perHour(o.dph_total)}</b>
                <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={g.disabled || props.busy} title={g.reason || undefined} onClick={() => props.onOffer(o)}>Choose</button>
              </span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

type Note = { text: string; tone: 'ok' | 'warn' | 'err' }

/** The Hugging Face bucket of a send: sign in (a token typed once, cleared at once, never kept or shown), pick one of your buckets or type
 *  owner/name, check it (a public bucket is warned about), create a private one, save it as the default. Signing in and creating are
 *  this PC only (greyed with the reason elsewhere). The "right bucket" confirmation stays: the send checks the bucket again itself. */
function BucketBox({ c, set, signedHint, local }: { c: SendChoice; set: (patch: Partial<SendChoice>) => void; signedHint: boolean | null; local: boolean }) {
  const [hf, setHf] = useState<HfState | null>(null)
  const [token, setToken] = useState('')
  const [busy, setBusy] = useState<'' | 'login' | 'check' | 'create' | 'read'>('')
  const [note, setNote] = useState<Note | null>(null)
  const [canCreate, setCanCreate] = useState(false)
  const [save, setSave] = useState<boolean | null>(null)
  const [startDefault, setStartDefault] = useState<string | null | undefined>(undefined) // the default as first read: saving one does not untick the box
  const [err, setErr] = useState('')
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  const read = useCallback(async () => {
    setBusy('read')
    try {
      const s = await sendCalls.hfState(true)
      if (alive.current) { setHf(s); setErr(s.error ?? ''); setStartDefault((d) => (d === undefined ? s.default : d)) }
    } catch (e) {
      if (alive.current) setErr(errorText(e))
    } finally {
      if (alive.current) setBusy('')
    }
  }, [])
  useEffect(() => { void read() }, [read])

  const signed = hf ? hf.signed_in : signedHint
  const buckets = hf?.buckets ?? []
  const saveDefault = save ?? !startDefault
  const forget = () => { setNote(null); setCanCreate(false) }
  const pick = (bucket: string) => { set({ bucket, bucketConfirmed: false }); forget() }

  const signIn = async () => {
    const t = token
    setToken('') // cleared at once: the box never holds it while the request is on its way
    if (!t.trim()) return
    setBusy('login')
    setErr('')
    try {
      await sendCalls.hfLogin(t)
      if (alive.current) setNote({ text: 'Signed in to Hugging Face.', tone: 'ok' })
      await read()
    } catch (e) {
      if (alive.current) setErr(errorText(e, 'Hugging Face did not accept that token.'))
    } finally {
      if (alive.current) setBusy('')
    }
  }
  const check = async () => {
    const bucket = c.bucket.trim()
    if (!bucketValid(bucket)) { setNote({ text: 'A bucket is named owner/name.', tone: 'warn' }); setCanCreate(false); return }
    setBusy('check')
    setErr('')
    try {
      const r = await sendCalls.hfCheck(bucket, saveDefault)
      if (!alive.current) return
      const t = bucketCheckText(r)
      setNote({ text: t.text, tone: t.tone })
      setCanCreate(t.canCreate && local)
      if (r.saved_default) setHf((h) => (h ? { ...h, default: bucket } : h))
    } catch (e) {
      if (alive.current) { setNote({ text: errorText(e, 'That bucket could not be checked.'), tone: 'err' }); setCanCreate(false) }
    } finally {
      if (alive.current) setBusy('')
    }
  }
  const create = async () => {
    const bucket = c.bucket.trim()
    setBusy('create')
    setErr('')
    try {
      await sendCalls.hfCreate(bucket)
      if (!alive.current) return
      setBusy('')
      await check()
      if (alive.current) void read()
    } catch (e) {
      if (alive.current) { setNote({ text: errorText(e, 'The bucket could not be created.'), tone: 'err' }); setBusy('') }
    }
  }

  return (
    <div className="sd-bucket">
      <label className="tc-dlg__f"><span>Hugging Face bucket (owner/name)</span>
        <input className="rz-input" value={c.bucket} spellCheck={false} autoComplete="off" onChange={(e) => pick(e.target.value)} />
      </label>
      {signed === false && (
        <div className="sd-hfin" data-hf="sign-in">
          <p className="rz-faint sd-small">{hfSignInNote(signed, local)}</p>
          {local && (
            <div className="sd-after">
              <label className="tc-dlg__f"><span>Hugging Face access token (write access)</span>
                <input className="rz-input" type="password" autoComplete="off" spellCheck={false} aria-label="Hugging Face access token" value={token} onChange={(e) => setToken(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); void signIn() } }} />
              </label>
              <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy !== '' || !token.trim()} onClick={() => void signIn()}>Sign in</button>
            </div>
          )}
          <p className="rz-faint sd-small">You can also add the token under <a href={SETTINGS_HREF} target="_blank" rel="noopener noreferrer">Settings, Keys</a>{local ? '' : ' on the PC'}, then <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy !== ''} onClick={() => void read()}>look again</button>.</p>
        </div>
      )}
      {signed === true && <p className="rz-faint sd-small" data-hf="signed-in">Signed in to Hugging Face.</p>}
      {buckets.length > 0 && (
        <label className="tc-dlg__f"><span>Your buckets</span>
          <select className="rz-select" aria-label="Your Hugging Face buckets" value={buckets.some((b) => b.id === c.bucket.trim()) ? c.bucket.trim() : ''} onChange={(e) => { if (e.target.value) pick(e.target.value) }}>
            <option value="">Pick one...</option>
            {buckets.map((b) => <option key={b.id} value={b.id}>{b.id}{b.private === false ? ' (public)' : ''}</option>)}
          </select>
        </label>
      )}
      {hf?.default && <p className="rz-faint sd-small">Your default bucket is {hf.default}.</p>}
      {signed !== false && (
        <div className="sd-after">
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy !== '' || !c.bucket.trim()} onClick={() => void check()}>Use this bucket</button>
          {canCreate && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy !== '' || !local} title={local ? undefined : LOCAL_REASON} onClick={() => void create()}>Create it (private)</button>}
          <CheckBox checked={saveDefault} onChange={() => setSave(!saveDefault)} label="Save as my default bucket" />
        </div>
      )}
      {note && <p className={note.tone === 'err' ? 'sd-err sd-small' : `sd-small${note.tone === 'warn' ? ' sd-why' : ''}`} role={note.tone === 'ok' ? 'status' : 'alert'} data-bucket-note={note.tone}>{note.text}</p>}
      {err && <p className="sd-err sd-small" role="alert">{err}</p>}
      <div className="sd-confirm"><CheckBox checked={c.bucketConfirmed} onChange={() => set({ bucketConfirmed: !c.bucketConfirmed })} label="This is the right bucket" /><span>This is the bucket to use. The send checks it again.</span></div>
    </div>
  )
}

const DRIVE_ZIP = 'Google Drive zip, downloaded by the instance'
const DRIVE_LORA = 'Google Drive, downloaded by the instance'
type Blocker = SendPreview['blockers'][number]

/** A blocker under the row (or in the section) of what it names: the name is there already, so only its reason. */
function RowBlocker({ b }: { b: Blocker }) {
  const text = blockerText(b)
  const why = b.path && text.startsWith(`${b.path}: `) ? text.slice(b.path.length + 2) : text
  return <span className="sd-err sd-small" data-blocker={b.key}><I.Error className="rz-icon" aria-hidden />{why.charAt(0).toUpperCase() + why.slice(1)}</span>
}

function PreviewStage({ p, c, onChange, blocked, result, local }: { p: SendPreview; c: SendChoice; onChange: (c: SendChoice) => void; blocked: string; result: SendResult | null; local: boolean }) {
  const set = (patch: Partial<SendChoice>) => onChange({ ...c, ...patch })
  const bucketUsed = p.files.some((f) => c.choices[f.key] === 'bucket')
  const t = p.target
  const rentTarget = isRentTarget(t) ? t : null
  // The server's upload_text already names the assumed speed ("... at 100 Mbit/s ..."): say it once.
  const timer = timerLine(p, c)
  const uploadsLine = useMemo(() => p.upload_text || (p.assumed_mbps && (p.datasets_upload_bytes || p.files_bytes) ? `Speed assumed: about ${p.assumed_mbps} Mbit/s.` : ''), [p])
  // blockers of a dataset or of the LoRA to continue from stand in their section too: a blocked one may have no row
  const datasetBlockers = p.blockers.filter((b) => blockerPlace(b) === 'dataset')
  const loraBlockers = p.blockers.filter((b) => blockerPlace(b) === 'lora')
  const otherDatasetBlockers = datasetBlockers.filter((b) => !p.datasets.some((d) => d.name === b.path))
  const continued = (f: SendPreview['files'][number]) => Array.isArray(f.keys) && f.keys.includes('resume_from')
  const otherLoraBlockers = p.files.some(continued) ? [] : loraBlockers
  return (
    <div className="sd-prev">
      {result && result.kind !== 'changed' && <p className={`sd-note${result.kind === 'refused' || result.kind === 'local_only' ? ' sd-note--err' : ''}`} role="alert">{result.text}</p>}
      {p.blockers.length > 0 && (
        <div className="sd-block" role="alert">
          <b>This cannot be sent yet</b>
          <ul>{p.blockers.map((b, i) => <li key={i}>{blockerText(b)}{b.path && !blockerText(b).startsWith(`${b.path}: `) ? <span className="rz-faint"> {b.path}</span> : null}</li>)}</ul>
        </div>
      )}
      {[...p.warnings, ...(rentTarget?.warnings ?? [])].length > 0 && <ul className="sd-warn">{[...p.warnings, ...(rentTarget?.warnings ?? [])].map((w, i) => <li key={i}><I.Warn className="rz-icon" aria-hidden />{w}</li>)}</ul>}
      {p.notes.length > 0 && <ul className="sd-notes">{p.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>}
      <p className="sd-line"><b>Target</b> {rentTarget ? `Rent a new instance${rentTarget.price_per_hour != null ? ` at ${perHour(rentTarget.price_per_hour)}` : ''}${rentTarget.disk_gb ? `, ${rentTarget.disk_gb} GB disk` : ''}` : instanceTitle(t as InstancePreviewTarget)}</p>

      {p.changes.length > 0 && (
        <details className="sd-det"><summary>{p.changes.length} {p.changes.length === 1 ? 'setting changes' : 'settings change'} for the instance</summary>
          <ul>{p.changes.map((x) => <li key={x.key}><b>{x.key}</b>: {String(x.old)} to {String(x.new)}<span className="rz-faint"> {x.reason}</span></li>)}</ul>
        </details>
      )}

      {(p.datasets.length > 0 || otherDatasetBlockers.length > 0) && (
        <section aria-label="Datasets">
          <h3 className="sd-h">Datasets</h3>
          <ul className="sd-list">
            {p.datasets.map((d) => (
              <li key={d.path || d.name}>
                <b>{d.name}</b> <span className="rz-faint sd-small">{d.source?.store === 'drive' ? `${d.label || DRIVE_ZIP} · ${fmtBytes(d.source.size ?? d.bytes)}` : d.kind === 'hf_zip' ? `Hugging Face zip${d.source?.repo_id ? ` ${d.source.repo_id}` : ''}${d.source?.commit ? ` @ ${d.source.commit.slice(0, 8)}` : ''}` : `${d.files ?? '?'} files, ${fmtBytes(d.bytes)}`}{d.uploads ? ' · uploaded' : ''}</span>
                {d.source?.store === 'drive' && d.source.encrypted && <> <span className="rz-badge rz-badge--sm">Encrypted</span></>}
                {d.source?.store === 'drive' && d.source.cache && <> <span className="rz-badge rz-badge--sm">Saved cache</span></>}
                {datasetBlockers.filter((b) => b.path === d.name).map((b, i) => <RowBlocker key={i} b={b} />)}
              </li>
            ))}
            {otherDatasetBlockers.map((b, i) => <li key={`blocked${i}`}><b>{b.path}</b><RowBlocker b={b} /></li>)}
          </ul>
        </section>
      )}
      {p.zip_notes.length > 0 && <ul className="sd-notes">{p.zip_notes.map((n, i) => <li key={i}>{n}</li>)}</ul>}

      {(p.files.length > 0 || otherLoraBlockers.length > 0) && (
        <section aria-label="Model files">
          <h3 className="sd-h">Model files: how each gets there</h3>
          <ul className="sd-list">
            {p.files.map((f) => (
              <li key={f.key} className="sd-file" data-file={f.key}>
                <span className="sd-inst__main">
                  <b>{f.name}</b>
                  <span className="rz-faint sd-small">{f.source?.store === 'drive' ? DRIVE_LORA : f.kind === 'link' ? `Model link${f.source?.repo_id ? ` ${String(f.source.repo_id)}` : ''}${f.source?.commit ? ` @ ${String(f.source.commit).slice(0, 8)}` : ''}${f.source?.version ? ` v${String(f.source.version)}` : ''}` : f.kind}{f.bytes ? ` · ${fmtBytes(f.bytes)}` : ''}</span>
                  {continued(f) && loraBlockers.map((b, i) => <RowBlocker key={i} b={b} />)}
                </span>
                <select className="rz-select" aria-label={`How ${f.name} gets there`} value={c.choices[f.key] ?? ''} onChange={(e) => set({ choices: { ...c.choices, [f.key]: e.target.value } })}>
                  {!c.choices[f.key] && <option value="">Choose...</option>}
                  {f.options.map((o) => <option key={o.key} value={o.key}>{o.label}</option>)}
                </select>
              </li>
            ))}
            {otherLoraBlockers.map((b, i) => <li key={`blocked${i}`} className="sd-file"><span className="sd-inst__main"><b>{b.path}</b><RowBlocker b={b} /></span></li>)}
          </ul>
          {bucketUsed && (
            <BucketBox c={c} set={set} signedHint={p.bucket.signed_in} local={local} />
          )}
        </section>
      )}

      <section aria-label="Uploads">
        <h3 className="sd-h">Uploads</h3>
        <p className="sd-small">{uploadsLine || 'Nothing of this PC is uploaded.'}{p.datasets_upload_bytes ? ` Datasets: ${fmtBytes(p.datasets_upload_bytes)}.` : ''}{p.files_bytes ? ` Model files: ${fmtBytes(p.files_bytes)}.` : ''}</p>
        {p.needs_confirm && <div className="sd-confirm" data-confirm="uploads"><CheckBox checked={c.confirmUploads} onChange={() => set({ confirmUploads: !c.confirmUploads })} label="Confirm the uploads" /><span>Upload these files of this PC to the instance.</span></div>}
      </section>

      <section aria-label="After the run">
        <h3 className="sd-h">After the run</h3>
        <div className="sd-after">
          <select className="rz-select" aria-label="After the run" value={c.after} onChange={(e) => set({ after: e.target.value })}>
            {p.after.options.map((o) => <option key={o.key} value={o.key} disabled={!o.available}>{o.label}{o.available ? '' : ` (${o.why || 'not available'})`}</option>)}
          </select>
          {c.after !== 'leave' && (
            <label className="tc-dlg__f"><span>After this many idle minutes</span>
              <input className="rz-input" inputMode="numeric" value={String(c.idleMinutes)} onChange={(e) => set({ idleMinutes: Number(e.target.value.replace(/[^0-9]/g, '')) || 0 })} onBlur={() => set({ idleMinutes: clampIdle(c.idleMinutes) })} />
            </label>
          )}
        </div>
        {p.after.note && <p className="rz-faint sd-small">{p.after.note}</p>}
        {timer && (timer.warn
          ? <ul className="sd-warn" role="status" data-timer="warn"><li><I.Warn className="rz-icon" aria-hidden /><span><b>No start-up timer.</b> {timer.text}</span></li></ul>
          : <p className="rz-faint sd-small" data-timer="info">{timer.text}</p>)}
        {p.after.options.filter((o) => !o.available && o.why).map((o) => <p key={o.key} className="rz-faint sd-small">{o.label}: {o.why}</p>)}
      </section>

      <section aria-label="Cost">
        <h3 className="sd-h">Cost</h3>
        <p className="sd-small">
          {p.cost.per_hour != null ? `${perHour(p.cost.per_hour)}` : ''}{p.cost.adds_per_hour != null ? ` (adds ${perHour(p.cost.adds_per_hour)} to what you spend now)` : ''}
          {p.cost.credit != null ? ` · credit ${usd(p.cost.credit)}` : ''}{p.cost.hours_after != null ? ` · about ${p.cost.hours_after.toFixed(1)} h of credit left after` : ''}
        </p>
        {p.cost.note && <p className="rz-faint sd-small">{p.cost.note}</p>}
      </section>
      {blocked && <p className="sd-why" role="status">{blocked}</p>}
    </div>
  )
}

function SentStage({ result, local }: { result: SendResult; local: boolean }) {
  const sent = 'send' in result ? result.send : null
  const list = useSends(true, true)
  const live = list.data?.sends.find((x) => x.id === sent?.id) ?? sent
  return (
    <div className="sd-sent" role="status">
      <p className={`sd-note${result.kind === 'unknown' || result.kind === 'uncertain' ? ' sd-note--err' : ''}`}>{result.text}</p>
      {live && <SendCard send={live} local={list.data?.local ?? local} onChanged={() => list.reload()} />}
      {!live && <p className="rz-faint sd-small">Look at "Sending to vast.ai" on the Runs page for its steps.</p>}
    </div>
  )
}
