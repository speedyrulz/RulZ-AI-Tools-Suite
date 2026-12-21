import { AlertTriangle, Copy, KeyRound, Loader2, Plus } from 'lucide-react'
import { useEffect, useState } from 'react'
import { QUANT_KEY_NAMES, type QuantKeyName } from '@shared/quant'
import { KEY_LABEL, keySourceLabel } from '../../lib/keys'
import { keysInputDisabled, keysStorageReason, VAST_OFF_TEXT, VAST_RENTALS_ON } from '../../lib/quantVast'
import { useKeys } from '../../stores/keys'
import { copyText } from '../quant/RunCard'
import { Button, Card, Dialog, Field, Input, StatusChip } from '../ui'

function KeyRow({ name }: { name: QuantKeyName }) {
  const status = useKeys((s) => s.status)
  const loading = useKeys((s) => s.loading)
  const busy = useKeys((s) => s.busy)
  const save = useKeys((s) => s.save)
  const [value, setValue] = useState('')
  const [saving, setSaving] = useState(false)
  const [confirmClear, setConfirmClear] = useState(false)
  const locked = keysInputDisabled(status, loading)
  const set = status?.set[name] ?? false
  const from = status?.from?.[name] ?? null
  const own = from === 'app'
  const unreadable = status?.appUnreadable?.[name] ?? false
  const onSave = (): void => {
    const next = value
    if (!next.trim() || locked) return
    setSaving(true)
    // The typed key is dropped whether or not the save worked: it is not kept on screen.
    void save(name, next).then(() => {
      setSaving(false)
      setValue('')
    })
  }
  return (
    <Field label={KEY_LABEL[name]}>
      <div className="mb-2">
        <StatusChip tone={set ? 'ok' : 'idle'} label={keySourceLabel(from, status?.envVar?.[name])} />
        {unreadable && (
          <p className="mt-1.5 flex items-start gap-1.5 text-xs text-danger-text">
            <AlertTriangle size={12} className="mt-0.5 shrink-0" />
            The key saved in this app can't be read (it needs Windows encryption it does not have, or it no longer decrypts). {set ? 'The one above is used instead.' : 'Nothing else is set.'} Save it again to replace it.
          </p>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Input
          type="password"
          autoComplete="off"
          spellCheck={false}
          aria-label={KEY_LABEL[name]}
          placeholder={own ? 'Replace the stored key' : set ? 'Paste a key to use one in this app instead' : 'Paste a key'}
          value={value}
          disabled={locked || busy}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') onSave()
          }}
          className="min-w-48 flex-1"
        />
        <Button size="sm" disabled={locked || busy || saving || value.trim() === ''} onClick={onSave}>
          {saving ? <Loader2 size={14} className="animate-spin" /> : null}
          Save
        </Button>
        <Button
          size="sm"
          variant="ghost"
          disabled={loading || !status || busy || (!own && !unreadable)}
          title={set && !own && !unreadable ? 'This key is not saved in this app, so there is nothing to clear here.' : undefined}
          onClick={() => setConfirmClear(true)}
        >
          Clear
        </Button>
      </div>
      <Dialog
        open={confirmClear}
        onOpenChange={setConfirmClear}
        title={`Delete the stored ${KEY_LABEL[name]}?`}
        footer={
          <>
            <Button onClick={() => setConfirmClear(false)}>Keep it</Button>
            <Button
              variant="danger"
              onClick={() => {
                setConfirmClear(false)
                setValue('')
                void save(name, '')
              }}
            >
              Delete it
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-muted">Delete the stored {KEY_LABEL[name]}? You will need to enter it again.</p>
        <p className="mt-2 text-xs text-faint">
          This removes only the key saved in this app. If the environment or a key saved on this PC has one, the app uses that one afterwards.
        </p>
      </Dialog>
    </Field>
  )
}

/** Cloud keys and the app SSH key. Values are typed once and never shown again. */
export function CloudKeysCard() {
  const status = useKeys((s) => s.status)
  const loading = useKeys((s) => s.loading)
  const busy = useKeys((s) => s.busy)
  const error = useKeys((s) => s.error)
  const load = useKeys((s) => s.load)
  const importEnv = useKeys((s) => s.importEnv)
  const createSshKey = useKeys((s) => s.createSshKey)
  const addSshKeyToVast = useKeys((s) => s.addSshKeyToVast)
  const [confirmAdd, setConfirmAdd] = useState(false)
  const locked = keysInputDisabled(status, loading)
  const storage = keysStorageReason(status)
  const ssh = status?.sshKey
  // Off while vast.ai rentals are not available on Windows (the main process refuses with the same text).
  const canAdd = VAST_RENTALS_ON && !!status?.set.VAST_API_KEY && !!ssh?.exists && !busy

  useEffect(() => {
    void load()
  }, [load])

  return (
    <Card
      title="Cloud keys"
      description="A key saved here is stored encrypted on this PC and not shown again. Where this app has none, it uses the one in the environment or the one saved on this PC (shared with the suite launcher and the other RulZ apps). A vast.ai rental needs the vast.ai key. Use a bucket-scoped Hugging Face token when you can: a build sends it to the rented machine."
    >
      <div className="space-y-5">
        {loading && (
          <p className="inline-flex items-center gap-2 text-[13px] text-muted">
            <Loader2 size={14} className="animate-spin" />
            Checking keys.
          </p>
        )}
        {storage && (
          <p className="flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] text-danger-text">
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {storage}
          </p>
        )}
        {error && !status && !loading && <p className="text-[13px] break-words text-danger-text">{error}</p>}
        {!status && !loading && (
          <Button size="sm" onClick={() => void load()}>
            Check again
          </Button>
        )}
        {QUANT_KEY_NAMES.map((name) => (
          <KeyRow key={name} name={name} />
        ))}
        <Button size="sm" disabled={locked || busy} onClick={() => void importEnv()}>
          <KeyRound size={14} />
          Import from a .env file
        </Button>

        <div className="space-y-3 border-t border-border pt-4">
          <div className="text-[13px] font-medium">App SSH key</div>
          <p className="text-xs text-faint">A key this app creates, used only to reach a machine it rents. It is not added to your vast.ai account until you ask. vast.ai rentals are not available on Windows yet.</p>
          <StatusChip tone={ssh?.exists ? 'ok' : 'idle'} label={ssh?.exists ? 'Created' : 'Not created'} />
          {!ssh?.exists && (
            <div>
              <Button size="sm" disabled title={VAST_OFF_TEXT} onClick={() => void createSshKey()}>
                <Plus size={14} />
                Create
              </Button>
            </div>
          )}
          {ssh?.exists && (
            <div className="space-y-2">
              {ssh.fingerprint && (
                <p className="text-xs break-all text-muted">
                  Fingerprint <span className="font-mono text-text">{ssh.fingerprint}</span>
                </p>
              )}
              {ssh.publicKey && (
                <div className="flex items-start gap-2">
                  <pre className="min-w-0 flex-1 font-mono text-xs break-all whitespace-pre-wrap text-body">{ssh.publicKey}</pre>
                  <Button size="sm" variant="ghost" onClick={() => copyText(ssh.publicKey ?? '', 'Public key copied')}>
                    <Copy size={14} />
                    Copy
                  </Button>
                </div>
              )}
              <Button size="sm" disabled={!canAdd} title={VAST_OFF_TEXT} onClick={() => setConfirmAdd(true)}>
                Add to my vast.ai account
              </Button>
              {!status?.set.VAST_API_KEY && <p className="text-xs text-faint">Set the vast.ai API key first.</p>}
            </div>
          )}
        </div>
      </div>
      <Dialog
        open={confirmAdd}
        onOpenChange={setConfirmAdd}
        title="Add the key to vast.ai?"
        footer={
          <>
            <Button onClick={() => setConfirmAdd(false)}>Do not add it</Button>
            <Button
              variant="primary"
              disabled={!canAdd}
              onClick={() => {
                setConfirmAdd(false)
                void addSshKeyToVast()
              }}
            >
              Add the key
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-muted">This adds this public key to the vast.ai account. You can remove it there.</p>
      </Dialog>
    </Card>
  )
}
