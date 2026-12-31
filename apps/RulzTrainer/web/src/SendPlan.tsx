// What a send takes along, as the dialogs of both clouds show it: what stops it, what is worth knowing, the datasets, how each model
// file gets there (with the Hugging Face bucket) and the uploads to confirm. The rest of a dialog is its cloud's own.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as I from './icons'
import { CheckBox } from './ui'
import { errorText, LOCAL_REASON } from './gpusModel'
import { SETTINGS_HREF } from './route'
import { blockerPlace, blockerText, bucketCheckText, bucketValid, fmtBytes, hfSignInNote, sendCalls, type FileChoice, type HfState, type PlanView } from './sendModel'

type Note = { text: string; tone: 'ok' | 'warn' | 'err' }

/** The Hugging Face bucket of a send: sign in (a token typed once, cleared at once, never kept or shown), pick one of your buckets or type
 *  owner/name, check it (a public bucket is warned about), create a private one, save it as the default. Signing in and creating are
 *  this PC only (greyed with the reason elsewhere). The "right bucket" confirmation stays: the send checks the bucket again itself. */
function BucketBox({ c, set, signedHint, local }: { c: FileChoice; set: (patch: Partial<FileChoice>) => void; signedHint: boolean | null; local: boolean }) {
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
type Blocker = PlanView['blockers'][number]

/** A blocker under the row (or in the section) of what it names: the name is there already, so only its reason. */
function RowBlocker({ b }: { b: Blocker }) {
  const text = blockerText(b)
  const why = b.path && text.startsWith(`${b.path}: `) ? text.slice(b.path.length + 2) : text
  return <span className="sd-err sd-small" data-blocker={b.key}><I.Error className="rz-icon" aria-hidden />{why.charAt(0).toUpperCase() + why.slice(1)}</span>
}

/** What stops the send, its warnings (`more`: the dialog's own) and its notes. */
export function PlanHead({ p, more = [] }: { p: PlanView; more?: string[] }) {
  const warnings = [...p.warnings, ...more]
  return (
    <>
      {p.blockers.length > 0 && (
        <div className="sd-block" role="alert">
          <b>This cannot be sent yet</b>
          <ul>{p.blockers.map((b, i) => <li key={i}>{blockerText(b)}{b.path && !blockerText(b).startsWith(`${b.path}: `) ? <span className="rz-faint"> {b.path}</span> : null}</li>)}</ul>
        </div>
      )}
      {warnings.length > 0 && <ul className="sd-warn">{warnings.map((w, i) => <li key={i}><I.Warn className="rz-icon" aria-hidden />{w}</li>)}</ul>}
      {p.notes.length > 0 && <ul className="sd-notes">{p.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>}
    </>
  )
}

/** The datasets, the model files and the uploads. `place`: where they go ("the instance"); `assumed`: the upload speed that the server guessed with. */
export function PlanParts({ p, c, set, local, place, assumed }: { p: PlanView; c: FileChoice; set: (patch: Partial<FileChoice>) => void; local: boolean; place: string; assumed?: number | null }) {
  const bucketUsed = p.files.some((f) => c.choices[f.key] === 'bucket')
  // The server's upload_text already names the assumed speed ("... at 100 Mbit/s ..."): say it once.
  const uploadsLine = useMemo(() => p.upload_text || (assumed && (p.datasets_upload_bytes || p.files_bytes) ? `Speed assumed: about ${assumed} Mbit/s.` : ''), [p, assumed])
  // blockers of a dataset or of the LoRA to continue from stand in their section too: a blocked one may have no row
  const datasetBlockers = p.blockers.filter((b) => blockerPlace(b) === 'dataset')
  const loraBlockers = p.blockers.filter((b) => blockerPlace(b) === 'lora')
  const otherDatasetBlockers = datasetBlockers.filter((b) => !p.datasets.some((d) => d.name === b.path))
  const continued = (f: PlanView['files'][number]) => Array.isArray(f.keys) && f.keys.includes('resume_from')
  const otherLoraBlockers = p.files.some(continued) ? [] : loraBlockers
  return (
    <>
      {p.changes.length > 0 && (
        <details className="sd-det"><summary>{p.changes.length} {p.changes.length === 1 ? 'setting changes' : 'settings change'} for {place}</summary>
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
        {p.needs_confirm && <div className="sd-confirm" data-confirm="uploads"><CheckBox checked={c.confirmUploads} onChange={() => set({ confirmUploads: !c.confirmUploads })} label="Confirm the uploads" /><span>Upload these files of this PC to {place}.</span></div>}
      </section>
    </>
  )
}
