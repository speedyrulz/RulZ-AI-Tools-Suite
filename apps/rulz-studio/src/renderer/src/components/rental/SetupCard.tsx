import type { RentalState } from '@shared/rental'
import { AlertTriangle, CheckCircle2, KeyRound } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { cn } from '../../lib/format'
import { useRental } from '../../stores/rental'
import { Button, Card, Input, Spinner } from '../ui'

/** A secret field: the text is typed here, handed over once and cleared at the same moment. It is never kept anywhere else. */
function SecretField({ label, placeholder, busy, disabled, onSave }: { label: string; placeholder: string; busy: boolean; disabled?: boolean; onSave: (value: string) => void }) {
  const [value, setValue] = useState('')
  const save = (): void => {
    const v = value.trim()
    if (!v) return
    // cleared first: the key must not stay in the page while the call runs
    setValue('')
    onSave(v)
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      <div className="min-w-60 flex-1">
        <Input
          type="password"
          aria-label={label}
          placeholder={placeholder}
          autoComplete="off"
          spellCheck={false}
          value={value}
          disabled={disabled}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !busy) save()
          }}
        />
      </div>
      <Button disabled={disabled || busy || value.trim() === ''} onClick={save}>
        Save
      </Button>
    </div>
  )
}

function Row({ title, ok, missing, children }: { title: string; ok: boolean; missing: boolean; children: ReactNode }) {
  return (
    <div className={cn('space-y-2 rounded-lg border p-3', missing ? 'border-warn/40 bg-panel-2' : 'border-border bg-panel')}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-[13px] font-medium">
          <KeyRound size={14} className="text-muted" aria-hidden />
          {title}
        </div>
        {ok ? (
          <span className="inline-flex items-center gap-1.5 text-[13px] font-medium text-ok-text">
            <CheckCircle2 size={14} className="text-ok" aria-hidden />
            Saved
          </span>
        ) : missing ? (
          <span className="inline-flex items-center gap-1.5 text-[13px] font-medium text-warn-text">
            <AlertTriangle size={14} aria-hidden />
            Missing
          </span>
        ) : (
          <span className="text-[13px] text-faint">Optional</span>
        )}
      </div>
      {children}
    </div>
  )
}

/** The vast.ai key, this PC's ssh key and the Hugging Face token: what is missing is prominent, the rest is one line. */
export function SetupView({ state, busy, onVastKey, onRemoveVastKey, onHfToken, onRemoveHfToken, onAddSsh }: {
  state: RentalState
  busy: string | null
  onVastKey: (key: string) => void
  onRemoveVastKey: () => void
  onHfToken: (token: string) => void
  onRemoveHfToken: () => void
  onAddSsh: () => void
}) {
  const { keys, ssh } = state
  const [replaceVast, setReplaceVast] = useState(false)
  const [replaceHf, setReplaceHf] = useState(false)
  const working = busy !== null
  return (
    <Card title="Set-up" description="Keys stay on this PC and are never shown again after you save them.">
      <div className="space-y-3">
        <Row title="vast.ai API key" ok={keys.vastKeySet} missing={!keys.vastKeySet}>
          {keys.vastKeySet && !replaceVast ? (
            <div className="flex flex-wrap items-center gap-2">
              <Button size="sm" disabled={working} onClick={() => setReplaceVast(true)}>
                Replace
              </Button>
              <Button size="sm" variant="ghost" disabled={working} onClick={onRemoveVastKey}>
                Remove
              </Button>
              <span className="text-xs text-faint">RulZ Render needs the key to rent, stop and destroy.</span>
            </div>
          ) : (
            <>
              <SecretField
                label="vast.ai API key"
                placeholder="Paste your vast.ai API key"
                busy={working}
                onSave={(v) => {
                  setReplaceVast(false)
                  onVastKey(v)
                }}
              />
              <p className="text-xs text-faint">Make one in your vast.ai account, under API keys.</p>
            </>
          )}
        </Row>

        <Row title="ssh key of this PC" ok={ssh.onAccount === true} missing={ssh.onAccount === false || !ssh.available}>
          {!ssh.available ? (
            <p className="text-[13px] text-warn-text">{ssh.error || 'This PC has no ssh key. Make one with ssh-keygen, then come back.'}</p>
          ) : ssh.onAccount === true ? (
            <p className="text-xs text-faint">The public key of this PC is on your vast.ai account, so RulZ Render can reach a rental.</p>
          ) : (
            <div className="flex flex-wrap items-center gap-2">
              <Button disabled={working || !keys.vastKeySet} onClick={onAddSsh}>
                {busy === 'ssh' && <Spinner size={14} />}
                Add ssh key to vast.ai
              </Button>
              <span className="text-xs text-faint">
                {!keys.vastKeySet
                  ? 'Save the vast.ai key first.'
                  : ssh.onAccount === null
                    ? 'Not checked yet. RulZ Render checks it when you search or rent.'
                    : 'Only the public half is sent. Without it RulZ Render cannot reach the rental.'}
              </span>
            </div>
          )}
          {ssh.available && ssh.error && <p className="text-xs text-warn-text">{ssh.error}</p>}
        </Row>

        <Row title="Hugging Face token" ok={keys.hfTokenSet} missing={false}>
          {keys.hfTokenSet && !replaceHf ? (
            <div className="flex flex-wrap items-center gap-2">
              <Button size="sm" disabled={working} onClick={() => setReplaceHf(true)}>
                Replace
              </Button>
              <Button size="sm" variant="ghost" disabled={working} onClick={onRemoveHfToken}>
                Remove
              </Button>
            </div>
          ) : (
            <SecretField
              label="Hugging Face token"
              placeholder="Paste a Hugging Face token"
              busy={working}
              onSave={(v) => {
                setReplaceHf(false)
                onHfToken(v)
              }}
            />
          )}
          <p className="text-xs text-faint">Only needed for files marked gated, such as Ideogram&apos;s. The token is used on this PC and never sent to the rental.</p>
        </Row>
      </div>
    </Card>
  )
}

export function SetupCard() {
  const state = useRental((s) => s.state)
  const busy = useRental((s) => s.busy)
  const saveVast = useRental((s) => s.saveVastKey)
  const saveHf = useRental((s) => s.saveHfToken)
  const addSsh = useRental((s) => s.addSshKey)
  if (!state) return null
  return (
    <SetupView
      state={state}
      busy={busy}
      onVastKey={(k) => void saveVast(k)}
      onRemoveVastKey={() => void saveVast('')}
      onHfToken={(t) => void saveHf(t)}
      onRemoveHfToken={() => void saveHf('')}
      onAddSsh={() => void addSsh()}
    />
  )
}
