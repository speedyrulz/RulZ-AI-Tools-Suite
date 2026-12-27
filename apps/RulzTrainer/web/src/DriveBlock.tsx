// GPUs > Automatic downloads: the Google Drive connection (docs/fleet-drive-contract.md, sections 6 and 7). The client ID and
// secret, typed or from the file Google gives, go to this PC's server only; the boxes are emptied once they are saved.
// Below it the list of what is in Google Drive (DriveLibrary). Disconnect and a change of client say first what is in the
// way: download rules, datasets and caches (409 in_use), or a copy that a rental downloads now (409 lent).
import { useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError, sendJson } from './api'
import { Dialog } from './ui'
import { toast } from './toast'
import { openTopic } from './helpStore'
import { driveBadge, driveUseLine, errorText, LOCAL_REASON } from './gpusModel'
import type { DriveAnswer, DriveUse } from './gpusModel'
import { useRoute, type Route } from './useGpus'
import { DriveLibrary } from './DriveLibrary'

const DRIVE = '/api/v1/fleet/drive'
const WAITING_EVERY = 2000
const IDLE_EVERY = 30_000
export const DRIVE_TOPIC = 'google-drive'

/** 409 in_use of DELETE /fleet/drive: the download rules that name Drive, and the datasets and caches that are there. */
interface InUse { uses: DriveUse[]; datasets: string[]; caches: string[] }
/** 409 lent: copies a rental downloads now could not be deleted ([] names: Google could not be asked). The press that
 * met it is made again with `leave`. */
interface Lent { names: string[]; press: 'disconnect' | 'connect'; reset: boolean }

/** The connection, read again every 2 s while a sign-in is waiting for Google's page. */
export function useDrive(): Route<DriveAnswer> {
  const [every, setEvery] = useState(IDLE_EVERY)
  const route = useRoute<DriveAnswer>(DRIVE, every)
  const waiting = route.data?.state === 'waiting'
  useEffect(() => setEvery(waiting ? WAITING_EVERY : IDLE_EVERY), [waiting])
  return route
}

/** An answer as it is kept: without the sign-in address or the message of the press that got it. */
function kept(a: DriveAnswer): DriveAnswer {
  return { connected: a.connected, state: a.state, client: a.client, folder_url: a.folder_url, local: a.local, line: a.line, error: a.error, note: a.note }
}

function SetupSteps() {
  return (
    <>
      <ol className="gp-steps">
        <li>In the Google Cloud console, make a project.</li>
        <li>Enable the Google Drive API for it.</li>
        <li>Open Google Auth Platform, press Get started and choose External.</li>
        <li>Under Audience, press Publish app, or add yourself under Test users.</li>
        <li>Under Clients, press Create client, pick Desktop app, then press Download JSON.</li>
      </ol>
      <p className="gp-small rz-muted">Publishing asks for a home page and a privacy policy link. With a test user instead, the sign-in ends after 7 days and has to be made again.</p>
      <p className="gp-small"><a className="rz-link" href="https://console.cloud.google.com/" target="_blank" rel="noopener noreferrer">Open the Google Cloud console</a></p>
    </>
  )
}

export function DriveBlock({ drive, kinds, onChanged }: { drive: Route<DriveAnswer>; kinds: Record<string, string>; onChanged: () => void }) {
  const d = drive.data
  const [setup, setSetup] = useState(false)
  const [clientId, setClientId] = useState('')
  const [secret, setSecret] = useState('')
  const [file, setFile] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [address, setAddress] = useState('')
  const [inUse, setInUse] = useState<InUse | null>(null)
  const [lent, setLent] = useState<Lent | null>(null)
  const sending = useRef(false) // one press of Connect or Disconnect at a time
  const picker = useRef<HTMLInputElement>(null)

  if (!d) {
    return (
      <div className="gp-drive" id="gp-drive" role="group" aria-label="Google Drive" tabIndex={-1}>
        <h3 className="gp-sub">Google Drive</h3>
        {drive.error
          ? <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{`Google Drive could not be read: ${drive.error}`}</p>
          : <p className="gp-small rz-muted" role="status">Reading the Google Drive connection.</p>}
      </div>
    )
  }

  const off = !d.local
  const badge = driveBadge(d.state)
  const Icon = I[badge.icon]
  // the boxes: asked for when no client is kept (after Set up), or to use another one
  const form = !off && d.state !== 'ready' && (setup || (!d.client && d.state !== 'off'))
  const given = file != null || (clientId.trim() !== '' && secret.trim() !== '')

  /** A 409 lent of PUT or DELETE: asked about, and true; anything else is false. */
  const stillLent = (e: unknown, press: Lent['press'], reset: boolean): boolean => {
    if (!(e instanceof ApiError) || e.code !== 'lent') return false
    setLent({ names: (e.body as { names?: string[] }).names ?? [], press, reset })
    return true
  }

  const connect = async (leave = false) => {
    if (sending.current) return
    sending.current = true
    setLent(null)
    // the tab is opened in the press itself: a browser blocks one opened after the answers came
    const tab = window.open('', '_blank')
    if (tab) tab.opener = null
    setBusy(true)
    setError('')
    setAddress('')
    try {
      if (form) {
        const client = file != null ? { file } : { client_id: clientId.trim(), client_secret: secret.trim() }
        await sendJson('PUT', `${DRIVE}/client`, leave ? { ...client, leave: true } : client)
        setClientId('') // never kept after it was sent
        setSecret('')
        setFile(null)
        setSetup(false)
      }
      const now = await sendJson<DriveAnswer & { address: string }>('POST', `${DRIVE}/connect`)
      drive.setData(kept(now))
      setAddress(now.address)
      if (tab) tab.location.href = now.address
    } catch (e) {
      tab?.close()
      if (!stillLent(e, 'connect', false)) setError(errorText(e))
      drive.reload()
    }
    sending.current = false
    setBusy(false)
  }

  const disconnect = async (reset: boolean, leave = false) => {
    if (sending.current) return
    sending.current = true
    setBusy(true)
    setError('')
    try {
      const body = { ...(reset ? { reset: true } : {}), ...(leave ? { leave: true } : {}) }
      const r = await sendJson<DriveAnswer & { message: string }>('DELETE', DRIVE, reset || leave ? body : undefined)
      setInUse(null)
      setLent(null)
      setAddress('')
      drive.setData(kept(r))
      toast(r.message)
      onChanged()
    } catch (e) {
      const found = e instanceof ApiError && e.code === 'in_use' ? (e.body as Partial<InUse>) : null
      setInUse(found ? { uses: found.uses ?? [], datasets: found.datasets ?? [], caches: found.caches ?? [] } : null)
      setLent(null)
      if (stillLent(e, 'disconnect', reset)) {
        // still connected, but the rules are set to This PC by now
        if (reset) onChanged()
        drive.reload()
      } else if (!found) setError(errorText(e))
    }
    sending.current = false
    setBusy(false)
  }

  const pick = async (chosen: File | undefined) => {
    setError('')
    if (!chosen) return
    try {
      setFile(await chosen.text())
    } catch {
      setError('The file could not be read.')
    }
  }

  const connectButton = (label: string, primary: boolean, disabled: boolean) => (
    <button type="button" className={`rz-btn ${primary ? 'rz-btn--primary' : 'rz-btn--secondary'}`} disabled={off || busy || disabled} onClick={() => void connect()}>{label}</button>
  )

  return (
    <div className="gp-drive" id="gp-drive" role="group" aria-label="Google Drive" tabIndex={-1}>
      <div className="gp-drive__h">
        <h3 className="gp-sub">Google Drive</h3>
        <span className={`rz-badge rz-badge--sm${badge.cls}`} role="status"><Icon className="rz-icon" aria-hidden />{badge.word}</span>
        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={(e) => openTopic(DRIVE_TOPIC, e.currentTarget)}><I.Help className="rz-icon" aria-hidden />How to set it up</button>
      </div>
      <p className="gp-small rz-muted">{d.line}</p>
      {d.error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{`The sign-in did not work: ${d.error}`}</p>}
      {d.note && <p className="gp-err" role="alert"><I.Warn className="rz-icon" aria-hidden />{d.note}</p>}

      {d.state === 'waiting' && address && (
        <>
          <p className="gp-small rz-muted">If no tab opened, open Google's page with this button.</p>
          <div className="gp-row">
            <a className="rz-btn rz-btn--secondary" href={address} target="_blank" rel="noopener noreferrer"><I.ExternalLink className="rz-icon" aria-hidden />Open Google's page</a>
          </div>
        </>
      )}

      {form && (
        <>
          <SetupSteps />
          <div className="gp-grid2">
            <label className="gp-f"><span>Client ID</span>
              <input className="rz-input" autoComplete="off" spellCheck={false} value={clientId} disabled={busy || file != null} onChange={(e) => setClientId(e.target.value)} /></label>
            <label className="gp-f"><span>Client secret</span>
              <input className="rz-input" type="password" autoComplete="new-password" spellCheck={false} value={secret} disabled={busy || file != null} onChange={(e) => setSecret(e.target.value)} /></label>
          </div>
          <p className="gp-small rz-muted">Or give the JSON file that Download JSON saved, instead of the two boxes. It is sent to this PC's RulZ AI Trainer only.</p>
          <div className="gp-row">
            <input ref={picker} type="file" accept=".json,application/json" hidden aria-label="The JSON file from Google" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ''; void pick(f) }} />
            <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => picker.current?.click()}><I.Upload className="rz-icon" aria-hidden />Choose the JSON file</button>
            {file != null && (
              <>
                <span className="gp-drive__word"><I.Check className="rz-icon" aria-hidden />File chosen</span>
                <button type="button" className="rz-btn rz-btn--ghost" disabled={busy} onClick={() => setFile(null)}>Take it back</button>
              </>
            )}
          </div>
        </>
      )}

      <div className="gp-row">
        {d.state === 'off' && !d.client && !form && (
          <button type="button" className="rz-btn rz-btn--secondary" disabled={off} onClick={() => setSetup(true)}>Set up Google Drive</button>
        )}
        {form && connectButton('Connect', true, !given)}
        {!form && d.client && (d.state === 'off' || d.state === 'again') && connectButton('Connect', true, false)}
        {!form && d.state === 'waiting' && connectButton('Start again', false, false)}
        {d.client && d.state !== 'ready' && (
          <button type="button" className="rz-btn rz-btn--ghost" disabled={off || busy} onClick={() => { setSetup(!setup); setFile(null); setClientId(''); setSecret('') }}>{setup ? 'Keep the saved client' : 'Use another client ID'}</button>
        )}
        {setup && !d.client && <button type="button" className="rz-btn rz-btn--ghost" disabled={busy} onClick={() => { setSetup(false); setFile(null); setClientId(''); setSecret('') }}>Cancel</button>}
        {d.state === 'ready' && d.folder_url && (
          <a className="rz-btn rz-btn--secondary" href={d.folder_url} target="_blank" rel="noopener noreferrer"><I.ExternalLink className="rz-icon" aria-hidden />Open folder</a>
        )}
        {(d.state === 'ready' || d.state === 'again') && (
          <button type="button" className="rz-btn rz-btn--ghost" disabled={off || busy} onClick={() => void disconnect(false)}>Disconnect</button>
        )}
      </div>
      {d.state === 'ready' && !d.folder_url && <p className="gp-small rz-muted">The folder RulZ AI Trainer is made in My Drive with the first upload.</p>}
      {(d.state === 'ready' || d.state === 'again') && <p className="gp-small rz-muted">Files already in Drive stay there when you disconnect.</p>}
      {off && <p className="gp-note"><I.Info className="rz-icon" aria-hidden />{LOCAL_REASON}</p>}
      {error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}

      <DriveLibrary state={d.state} />

      {inUse && (
        <Dialog
          title="Disconnect Google Drive?"
          desc={[
            inUse.uses.length ? 'These download rules still save to Google Drive. Disconnecting sets them to This PC.' : '',
            inUse.datasets.length ? 'Some datasets have their zip in Google Drive. Until you connect again, a rental cannot get them from there.' : '',
            'Files already in Drive stay there.'
          ].filter(Boolean).join(' ')}
          onClose={() => setInUse(null)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setInUse(null)}>Keep connected</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => void disconnect(true)}>{inUse.uses.length ? 'Set to This PC and disconnect' : 'Disconnect anyway'}</button>
          </>}
        >
          <div className="gp-dlg">
            {inUse.uses.length > 0 && <ul className="gp-list" aria-label="Download rules">{inUse.uses.map((u, i) => <li key={`${u.run ?? ''}-${i}`}>{driveUseLine(u, kinds)}</li>)}</ul>}
            {inUse.datasets.length > 0 && (
              <>
                <p className="gp-small rz-muted">Datasets with their zip in Google Drive</p>
                <ul className="gp-list">{inUse.datasets.map((n) => <li key={n}>{n}</li>)}</ul>
              </>
            )}
            {inUse.caches.length > 0 && (
              <>
                <p className="gp-small rz-muted">Of these, with a saved cache there too</p>
                <ul className="gp-list">{inUse.caches.map((n) => <li key={n}>{n}</li>)}</ul>
              </>
            )}
          </div>
        </Dialog>
      )}

      {lent && (
        <Dialog
          title="A rental is downloading from Google Drive"
          desc="The temporary copy it downloads could not be deleted. If you go on, the copy may stay reachable by its link in Google Drive. You can delete it there, in the Lent folder of RulZ AI Trainer."
          onClose={() => setLent(null)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setLent(null)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => void (lent.press === 'connect' ? connect(true) : disconnect(lent.reset, true))}>Leave them and disconnect</button>
          </>}
        >
          <div className="gp-dlg">
            {lent.names.length > 0
              ? <ul className="gp-list">{lent.names.map((n, i) => <li key={`${n}-${i}`}>{n}</li>)}</ul>
              : <p className="gp-small rz-muted">Google could not be asked which files are shared.</p>}
          </div>
        </Dialog>
      )}
    </div>
  )
}
