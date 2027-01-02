// Settings > SaladCloud (only where SaladCloud is switched on): the API key, the organization and the project, this PC's public ssh
// key for the account there, and a check that all of it is right. The check runs by itself after a change, because a wrong key
// would leave an open machine without anybody who can stop it.
import { useCallback, useEffect, useState } from 'react'
import { getJson } from './api'
import { errorText, LOCAL_REASON } from './gpusModel'
import * as I from './icons'
import { KeyRow, type KeyStatus } from './KeysSection'
import { saladCalls, type SaladAccount } from './saladModel'
import { toast } from './toast'

const REMOVE_NOTE = 'This app cannot stop a SaladCloud machine without it. While a machine still needs the app, the key stays.'
const FROM_ENV = 'comes from an environment variable. Change it there.'

type Said = { text: string; ok: boolean } | null

export function SaladSettings() {
  const [a, setA] = useState<SaladAccount | null>(null)
  const [key, setKey] = useState<KeyStatus | null>(null)
  const [names, setNames] = useState<{ organization: string; project: string } | null>(null)
  const [error, setError] = useState('')
  const [said, setSaid] = useState<Said>(null)
  const [busy, setBusy] = useState(false)
  const [ssh, setSsh] = useState('')

  const load = useCallback(async (): Promise<SaladAccount | null> => {
    try {
      const [acct, keys] = await Promise.all([saladCalls.account(), getJson<{ keys: Record<string, KeyStatus> }>('/api/v1/settings/keys')])
      setA(acct)
      setKey(keys.keys.salad ?? null)
      setError('')
      return acct
    } catch (e) {
      setError(errorText(e))
      return null
    }
  }, [])
  useEffect(() => { void load() }, [load])

  const act = async (step: () => Promise<void>) => {
    setBusy(true)
    setError('')
    try {
      await step()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  const check = async () => {
    const r = await saladCalls.check()
    setSaid(r.ok ? { ok: true, text: 'Connected. SaladCloud accepts the key, the organization and the project.' } : { ok: false, text: r.message || 'SaladCloud could not be asked.' })
  }
  /** After a change: read what is set now, and ask SaladCloud when nothing is missing. */
  const changed = () => act(async () => {
    setSaid(null)
    if ((await load())?.ready) await check()
  })
  const save = () => void (busy || unchanged || act(async () => {
    setSaid(null)
    let now: SaladAccount
    try {
      now = await saladCalls.saveAccount(typed.organization.trim(), typed.project.trim())
    } catch (e) {
      throw new Error(`${errorText(e).replace(/\.?$/, '.')} Nothing was saved.`)
    }
    setA(now)
    setNames(null)
    toast('The organization and the project are saved.')
    if (now.ready) await check()
  }))
  const showSsh = () => act(async () => {
    const r = await saladCalls.ssh()
    if (r.key) setSsh(r.key)
    else setError(r.message || 'The ssh key of this PC could not be read.')
  })
  const copy = () => navigator.clipboard.writeText(ssh).then(() => toast('The ssh key is copied.'), () => toast('The browser would not copy it. Select the text and copy it by hand.', 'error'))

  const typed = names ?? { organization: a?.organization ?? '', project: a?.project ?? '' }
  const off = !a?.local || busy
  const env = (n: 'organization' | 'project') => !!a?.from_env.includes(n)
  const unchanged = !!a && typed.organization.trim() === a.organization && typed.project.trim() === a.project
  const field = (n: 'organization' | 'project', label: string) => (
    <label className="mv-f"><span className="rz-faint">{label}</span>
      <input className="rz-input" aria-label={label} spellCheck={false} autoComplete="off" value={typed[n]} disabled={off || env(n)} onChange={(e) => setNames({ ...typed, [n]: e.target.value })} />
      {env(n) && <span className="cv-hint">The {n} {FROM_ENV}</span>}
    </label>
  )
  return (
    <section className="st-card" aria-label="SaladCloud">
      <div className="st-card__h"><I.Cloud className="rz-icon" aria-hidden /><h2>SaladCloud</h2></div>
      <p className="cv-hint">A second cloud to train on, beside vast.ai. Its machines are other people's PCs, paid by the second.</p>
      <div className="st-body">
        {error && <p className="st-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        {!a && !error && <p className="rz-muted">Loading.</p>}
        {!a && error && <button type="button" className="rz-btn rz-btn--secondary" onClick={() => void load()}>Try again</button>}
        {a && (
          <>
            {!a.local && <p className="st-off"><I.Info className="rz-icon" aria-hidden />{LOCAL_REASON.replace(/\.$/, '')}</p>}
            {key && <KeyRow def={{ id: 'salad', label: 'SaladCloud API key' }} st={key} onChanged={() => void changed()} removeNote={REMOVE_NOTE} />}
            {field('organization', 'Organization')}
            {field('project', 'Project')}
            <p className="cv-hint">Both names are in the address of your project in <a className="rz-link" href={a.portal} target="_blank" rel="noopener noreferrer">the SaladCloud Portal</a>: organizations/NAME/projects/NAME. The API key is there too, under your user name, API Access.</p>
            <div className="fv-btns">
              <button type="button" className="rz-btn rz-btn--secondary" disabled={!a.local || !typed.organization.trim() || !typed.project.trim()} aria-disabled={busy || unchanged || undefined} onClick={save}>Save the names</button>
              <button type="button" className="rz-btn rz-btn--secondary" disabled={!a.local || !a.ready} aria-disabled={busy || undefined} title={a.ready ? undefined : 'Set the key, the organization and the project first'} onClick={() => { if (!busy) void act(check) }}>Check the connection</button>
            </div>
            {said && <p className={said.ok ? 'st-note' : 'st-err'} role={said.ok ? 'status' : 'alert'} data-salad-check>{said.ok ? <I.Check className="rz-icon" aria-hidden /> : <I.Error className="rz-icon" aria-hidden />}{said.text}</p>}
            {!ssh && <button type="button" className="rz-btn rz-btn--secondary" disabled={off} onClick={() => void showSsh()}>Show the ssh key</button>}
            <p className="cv-hint">SaladCloud lets this PC into a machine only with its ssh key. Copy the public key, then in the Portal open your user name, SSH Keys, and paste it there. An account has one ssh key: a new one replaces the old one.</p>
            {ssh && (
              <>
                <textarea className="rz-input sl-ssh" readOnly rows={3} aria-label="Public ssh key of this PC" value={ssh} autoFocus onFocus={(e) => e.target.select()} />
                <button type="button" className="rz-btn rz-btn--secondary" onClick={() => void copy()}><I.Copy className="rz-icon" aria-hidden />Copy the ssh key</button>
              </>
            )}
          </>
        )}
      </div>
    </section>
  )
}
