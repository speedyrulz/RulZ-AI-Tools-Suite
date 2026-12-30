import { Copy, Eye, EyeOff, RefreshCw, Smartphone, Unplug } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { PHONE_DEFAULT_PORT, type PhonePairing, type PhoneStatus } from '@shared/phone'
import { api } from '../../lib/api'
import { formatDateTime } from '../../lib/format'
import { errorMessage, guard, notifyError, notifyInfo } from '../../lib/notify'
import { Button, Card, ConfirmDialog, Field, NumberInput, StatusChip, Switch, type StatusTone } from '../ui'

/** What the line under the switch says about the state, or null when there is nothing to add. */
export function phoneStateLine(status: PhoneStatus): { tone: 'muted' | 'warn' | 'danger' | 'ok'; text: string } | null {
  if (!status.enabled) return null
  if (status.state === 'starting') return { tone: 'muted', text: 'Starting...' }
  if (status.state === 'no-tailscale') return { tone: 'warn', text: "Tailscale isn't connected on this computer. Start Tailscale and sign in; RulZ Render keeps checking." }
  if (status.state === 'error') return { tone: 'danger', text: status.error ?? 'Phone access could not start.' }
  if (status.state === 'on') return { tone: 'ok', text: 'On. Your phone can connect over Tailscale.' }
  return null
}

const TONE = { muted: 'text-muted', warn: 'text-warn-text', danger: 'text-danger-text', ok: 'text-ok-text' } as const

function chip(status: PhoneStatus): { tone: StatusTone; label: string } {
  if (!status.enabled) return { tone: 'idle', label: 'Off' }
  if (status.state === 'on') return { tone: 'ok', label: status.clients.length ? `${status.clients.length} connected` : 'On' }
  if (status.state === 'error') return { tone: 'danger', label: 'Error' }
  if (status.state === 'no-tailscale') return { tone: 'warn', label: 'No Tailscale' }
  return { tone: 'idle', label: 'Starting' }
}

async function copyText(value: string, what: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(value)
    notifyInfo(`${what} copied`)
  } catch (e) {
    notifyError(`Could not copy: ${errorMessage(e)}`)
  }
}

/** Phone access over Tailscale: the switch, the QR code to pair RulZ Studio for Android, and the phones connected now. */
export function PhoneAccessSection() {
  const [status, setStatus] = useState<PhoneStatus | null>(null)
  const [pairing, setPairing] = useState<PhonePairing | null>(null)
  const [showCode, setShowCode] = useState(false)
  const [busy, setBusy] = useState(false)
  const [confirmNew, setConfirmNew] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  /** Counts pairing requests, so a slow one cannot put an older code back on screen. */
  const pairingRequest = useRef(0)

  useEffect(() => {
    void api()
      .phone.status()
      .then(setStatus, (e) => setLoadError(errorMessage(e)))
    return api().on.phoneStatus(setStatus)
  }, [])

  const ready = status?.state === 'on'
  const where = `${status?.addresses.join() ?? ''}:${status?.port ?? ''}`
  useEffect(() => {
    if (!ready) {
      setPairing(null)
      return
    }
    const n = ++pairingRequest.current
    void api()
      .phone.pairing()
      .then(
        (p) => n === pairingRequest.current && setPairing(p),
        () => undefined
      )
    return () => {
      pairingRequest.current++
    }
  }, [ready, where])

  const toggle = async (enabled: boolean): Promise<void> => {
    setBusy(true)
    const next = await guard(() => api().phone.setEnabled(enabled))
    if (next) setStatus(next)
    setBusy(false)
  }
  const setPort = async (port: number): Promise<void> => {
    const next = await guard(() => api().phone.setPort(port))
    if (next) setStatus(next)
  }
  const newCode = async (): Promise<void> => {
    const n = ++pairingRequest.current
    const p = await guard(() => api().phone.newCode())
    if (p && n === pairingRequest.current) setPairing(p)
  }

  const c = status ? chip(status) : null
  return (
    <Card
      title="Phone access"
      description="Start renders, watch the queue and browse the gallery from RulZ Render for Android. Only your own devices on Tailscale can reach RulZ Render, and only with the pairing code."
      actions={c && <StatusChip tone={c.tone} label={c.label} />}
    >
      {!status ? (
        <p className="text-[13px] text-faint">{loadError ? `Could not read phone access: ${loadError}` : 'Loading...'}</p>
      ) : (
        <PhoneAccessBody
          status={status}
          pairing={pairing}
          showCode={showCode}
          busy={busy}
          onShowCode={setShowCode}
          onToggle={(v) => void toggle(v)}
          onPort={(p) => void setPort(p)}
          onNewCode={() => setConfirmNew(true)}
        />
      )}
      <ConfirmDialog
        open={confirmNew}
        onOpenChange={setConfirmNew}
        title="Make a new pairing code?"
        confirmLabel="New pairing code"
        onConfirm={() => void newCode()}
      >
        Phones that are paired now are disconnected and must pair again with the new code.
      </ConfirmDialog>
    </Card>
  )
}

function PhoneAccessBody({
  status,
  pairing,
  showCode,
  busy,
  onShowCode,
  onToggle,
  onPort,
  onNewCode
}: {
  status: PhoneStatus
  pairing: PhonePairing | null
  showCode: boolean
  busy: boolean
  onShowCode: (v: boolean) => void
  onToggle: (v: boolean) => void
  onPort: (port: number) => void
  onNewCode: () => void
}) {
  const line = phoneStateLine(status)
  const ready = status.state === 'on'
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-4">
        <div>
          <div className="text-[13px] font-medium">Let my phone connect</div>
          <div className="text-xs text-faint">While this is on, closing the window keeps RulZ Render running in the tray.</div>
        </div>
        <Switch label="Let my phone connect" checked={status.enabled} disabled={busy} onCheckedChange={onToggle} />
      </div>
      {line && (
        <p className={`text-[13px] ${TONE[line.tone]}`} aria-label="Phone access status">
          {line.text}
        </p>
      )}
      <Field label="Port" hint="The phone connects to this port on this computer's Tailscale address (1024 to 65535).">
        <NumberInput ariaLabel="Phone access port" className="w-32" value={status.port || PHONE_DEFAULT_PORT} min={1024} max={65535} step={1} onCommit={onPort} />
      </Field>
      {ready && pairing && (
        <div className="flex flex-wrap gap-4 rounded-lg border border-border bg-panel-2 p-3">
          <img
            src={`data:image/svg+xml;utf8,${encodeURIComponent(pairing.qrSvg)}`}
            alt="QR code for pairing the phone app"
            className="size-40 shrink-0 rounded-md bg-white p-1"
          />
          <div className="min-w-0 flex-1 space-y-1.5 text-[13px]">
            <p className="text-muted">
              Scan this with RulZ Render for Android, or tap <b className="text-text">Add computer</b> there and type:
            </p>
            <p className="flex items-center gap-1.5">
              Address: <span className="font-mono">{pairing.host}</span>
              {status.dnsName && <span className="truncate text-faint">({status.dnsName})</span>}
              <button className="text-muted hover:text-text" aria-label="Copy the address" onClick={() => void copyText(pairing.host, 'Address')}>
                <Copy size={13} />
              </button>
            </p>
            <p>
              Port: <span className="font-mono">{pairing.port}</span>
            </p>
            <p className="flex items-center gap-1.5">
              Pairing code: <span className="min-w-0 truncate font-mono">{showCode ? pairing.token : '*'.repeat(12)}</span>
              <button className="text-muted hover:text-text" aria-label={showCode ? 'Hide the code' : 'Show the code'} onClick={() => onShowCode(!showCode)}>
                {showCode ? <EyeOff size={14} /> : <Eye size={14} />}
              </button>
              <button className="text-muted hover:text-text" aria-label="Copy the pairing code" onClick={() => void copyText(pairing.token, 'Pairing code')}>
                <Copy size={13} />
              </button>
            </p>
            <p className="text-xs break-all text-faint">Link: {showCode ? pairing.url : pairing.url.replace(pairing.token, '...')}</p>
            <Button size="sm" onClick={onNewCode}>
              <RefreshCw size={14} />
              New pairing code
            </Button>
          </div>
        </div>
      )}
      {ready && (
        <div className="text-[13px]">
          {status.clients.length === 0 ? (
            <p className="text-faint">No phone connected right now.</p>
          ) : (
            <ul className="space-y-2">
              {status.clients.map((cl) => (
                <li key={cl.id} className="flex flex-wrap items-center gap-2 rounded-lg border border-border bg-panel-2 px-3 py-2">
                  <Smartphone size={14} className="shrink-0 text-ok" />
                  <span className="min-w-0 truncate font-medium">{cl.device}</span>
                  <span className="text-xs text-faint">
                    {cl.address}, connected {formatDateTime(cl.connectedAt)}
                  </span>
                  <Button size="sm" variant="ghost" className="ml-auto" onClick={() => void guard(() => api().phone.disconnect(cl.id))}>
                    <Unplug size={14} />
                    Disconnect
                  </Button>
                </li>
              ))}
            </ul>
          )}
          <p className="mt-2 text-xs text-faint">
            The first time, Windows may ask whether RulZ Render may use your networks. Allow it, or your phone cannot connect. RulZ Render must be running (it can stay in the
            tray) for the phone to reach it.
          </p>
        </div>
      )}
    </div>
  )
}
