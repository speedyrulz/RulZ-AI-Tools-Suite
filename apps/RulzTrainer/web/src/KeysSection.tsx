// Settings > Keys: whether the Hugging Face token, the Civitai token and the vast.ai key are set, and Set / Remove on this PC.
// A saved value is never shown: the box is a password box that is emptied after a save, and no text here repeats it.
import { useCallback, useEffect, useState } from 'react'
import * as I from './icons'
import { getJson, sendJson } from './api'
import { toast } from './toast'
import { Dialog } from './ui'

type KeyName = 'hf' | 'civitai' | 'vast' | 'salad'

export interface KeyStatus {
  set: boolean
  from: 'env' | 'saved' | null
  line: string
  local: boolean
}

const KEYS: { id: KeyName; label: string }[] = [
  { id: 'hf', label: 'Hugging Face token' },
  { id: 'civitai', label: 'Civitai token' },
  { id: 'vast', label: 'vast.ai API key' }
]

export const KEYS_REMOVE_WARNING = 'The other RulZ apps and the vast.ai / Hugging Face tools on this PC lose it too.'
const ELSEWHERE = 'Only from a browser on this PC'
const ENV_REASON = 'This key comes from an environment variable. Remove it there; it cannot be removed here.'

const errText = (e: unknown): string => (e instanceof Error ? e.message : 'The request failed')

/** `removeNote`: what else a removal means (SaladCloud's key is this app's only, and has its row in the SaladCloud card). */
export function KeyRow({ def, st, onChanged, removeNote = KEYS_REMOVE_WARNING }: { def: { id: KeyName; label: string }; st: KeyStatus; onChanged: () => void; removeNote?: string }) {
  const [value, setValue] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState(false)
  const off = !st.local
  const save = async () => {
    const token = value.trim()
    if (!token || busy) return
    setBusy(true)
    setError('')
    try {
      await sendJson('PUT', `/api/v1/settings/keys/${def.id}`, { token })
      setValue('') // never kept after it was sent
      toast(`The ${def.label} is saved.`)
      onChanged()
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const remove = async () => {
    setConfirm(false)
    setBusy(true)
    setError('')
    try {
      await sendJson('DELETE', `/api/v1/settings/keys/${def.id}`)
      toast(`The ${def.label} is removed.`)
      onChanged()
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const envBlocked = st.from === 'env'
  const removeOff = off || busy || !st.set || envBlocked
  return (
    <div className="kd-row" role="group" aria-label={def.label}>
      <div className="kd-row__head">
        <span className="kd-row__name">{def.label}</span>
        <span className={`rz-badge rz-badge--sm${st.set ? ' rz-badge--ok' : ''}`}>{st.set ? 'Set' : 'Not set'}</span>
      </div>
      {!(st.set === false && /not set\.?$/i.test(st.line)) && <p className="cv-hint kd-line">{st.line}</p>}
      <div className="kd-row__ctl">
        <input
          className="rz-input kd-input"
          type="password"
          autoComplete="new-password"
          spellCheck={false}
          aria-label={`New ${def.label}`}
          placeholder={st.set ? 'Paste a new value to replace it' : 'Paste it here'}
          value={value}
          disabled={off}
          readOnly={busy}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); void save() } }}
        />
        <button type="button" className="rz-btn rz-btn--secondary" disabled={off} aria-disabled={busy || !value.trim() || undefined} onClick={() => void save()}>Set</button>
        <button type="button" className="rz-btn rz-btn--ghost" disabled={removeOff} onClick={() => setConfirm(true)}><I.Trash className="rz-icon" aria-hidden />Remove</button>
      </div>
      {off && <p className="st-off"><I.Info className="rz-icon" aria-hidden />{ELSEWHERE}</p>}
      {!off && envBlocked && <p className="cv-hint">{ENV_REASON}</p>}
      {error && <p className="st-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {confirm && (
        <Dialog
          title={`Remove the ${def.label}?`}
          desc={removeNote}
          onClose={() => setConfirm(false)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setConfirm(false)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--danger" onClick={() => void remove()}>Remove</button>
          </>}
        />
      )}
    </div>
  )
}

export function KeysSection() {
  const [keys, setKeys] = useState<Record<string, KeyStatus> | null>(null)
  const [error, setError] = useState('')
  const load = useCallback(() => {
    getJson<{ keys: Record<string, KeyStatus> }>('/api/v1/settings/keys').then(
      (r) => { setKeys(r.keys); setError('') },
      (e: unknown) => setError(errText(e))
    )
  }, [])
  useEffect(load, [load])
  return (
    <section className="st-card" aria-label="Keys">
      <div className="st-card__h"><I.User className="rz-icon" aria-hidden /><h2>Keys</h2></div>
      <p className="cv-hint">The tokens that let this PC download models and rent vast.ai machines. They are kept on this PC and never shown again.</p>
      <div className="st-body">
        {error && <p className="st-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        {!keys && !error && <p className="rz-muted">Loading.</p>}
        {keys && KEYS.map((d) => (keys[d.id] ? <KeyRow key={d.id} def={d} st={keys[d.id]} onChanged={load} /> : null))}
      </div>
    </section>
  )
}
