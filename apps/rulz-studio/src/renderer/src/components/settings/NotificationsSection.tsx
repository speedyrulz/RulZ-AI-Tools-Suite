import { Bell } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../../lib/api'
import { guard } from '../../lib/notify'
import { Button, Card, Switch } from '../ui'

/** The card's content. `enabled` is undefined until it was read; `error` is why the test one did not appear. */
export function NotificationsBody({
  enabled,
  error,
  busy,
  onToggle,
  onTest
}: {
  enabled: boolean | undefined
  error: string | null
  busy: boolean
  onToggle: (v: boolean) => void
  onTest: () => void
}) {
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-4">
        <div>
          <div className="text-[13px] font-medium">Tell me about my rental</div>
          <div className="text-xs text-faint">
            When it is ready, its setup failed, it is about to be stopped or destroyed, it stopped or it is gone. Windows can hide these in its notification settings or with Do not disturb.
          </div>
        </div>
        <Switch label="Tell me about my rental" checked={enabled ?? true} disabled={enabled === undefined} onCheckedChange={onToggle} />
      </div>
      <Button size="sm" disabled={busy} onClick={onTest}>
        <Bell size={14} />
        Test
      </Button>
      {error && (
        <p role="alert" className="text-[13px] text-danger-text">
          {error}
        </p>
      )}
    </div>
  )
}

export function NotificationsSection() {
  const [enabled, setEnabled] = useState<boolean | undefined>(undefined)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    void guard(() => api().notifications.get()).then((s) => s && setEnabled(s.rental))
  }, [])

  const toggle = async (rental: boolean): Promise<void> => {
    const next = await guard(() => api().notifications.set({ rental }))
    if (next) setEnabled(next.rental)
  }
  const test = async (): Promise<void> => {
    setBusy(true)
    setError(null)
    const r = await guard(() => api().notifications.test())
    setError(r?.error ?? null)
    setBusy(false)
  }

  return (
    <Card title="Notifications">
      <NotificationsBody enabled={enabled} error={error} busy={busy} onToggle={(v) => void toggle(v)} onTest={() => void test()} />
    </Card>
  )
}
