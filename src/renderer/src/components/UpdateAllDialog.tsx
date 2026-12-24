import { Loader2 } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { firstTicks, type UpdateAllPlan } from '@shared/updateAll'
import { portNote } from '@shared/updateReopen'
import { errorMessage, invoke } from '../lib/api'
import { formatBytes } from '../lib/format'
import { useApps } from '../stores/apps'
import { Button, Checkbox, Dialog } from './ui'

/** The question of Update all when an app with an update is open. Only shown then (see updateAll in stores/apps.ts). */
export function UpdateAllDialog() {
  const plan = useApps((s) => s.updateAllPlan)
  // A new question starts with its own ticks.
  return plan && <Question key={plan.id} plan={plan} onClose={() => useApps.setState({ updateAllPlan: null })} />
}

function Question({ plan, onClose }: { plan: UpdateAllPlan; onClose: () => void }) {
  const [ticked, setTicked] = useState(() => firstTicks(plan))
  const [phase, setPhase] = useState<'ask' | 'starting' | 'failed'>('ask')
  const [error, setError] = useState<string | null>(null)
  const count = plan.now.length + ticked.length

  const go = (): void => {
    setPhase('starting')
    void invoke('apps:updateAll', plan.id, ticked)
      .then(onClose)
      .catch((e) => {
        setError(errorMessage(e))
        setPhase('failed')
      })
  }

  let footer
  if (phase === 'failed' || plan.now.length + plan.reopen.length === 0) footer = <Button onClick={onClose}>Close</Button>
  else if (phase === 'ask') {
    footer = (
      <>
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button variant="primary" disabled={!count} onClick={go}>
          {count ? `Update ${count} ${count === 1 ? 'app' : 'apps'}` : 'Update'}
        </Button>
      </>
    )
  }

  return (
    <Dialog open onOpenChange={(o) => !o && phase !== 'starting' && onClose()} title="Update all" footer={footer}>
      {phase === 'ask' ? (
        <UpdateAllGroups plan={plan} ticked={ticked} onTick={(id, on) => setTicked((t) => (on ? [...t, id] : t.filter((x) => x !== id)))} />
      ) : phase === 'starting' ? (
        <p className="flex items-center gap-2 text-[13px] text-muted">
          <Loader2 className="size-4 animate-spin text-accent" /> Starting the updates…
        </p>
      ) : (
        <p className="text-[13px] text-danger-text">{error}</p>
      )}
    </Dialog>
  )
}

function Group({ title, children }: { title: string; children: ReactNode }) {
  const id = useId()
  return (
    <section aria-labelledby={id}>
      <h3 id={id} className="font-semibold text-text">
        {title}
      </h3>
      {children}
    </section>
  )
}

/** What happens to which app; a group without apps is left out. */
export function UpdateAllGroups({ plan, ticked, onTick }: { plan: UpdateAllPlan; ticked: readonly string[]; onTick: (id: string, on: boolean) => void }) {
  const size = (bytes: number | null): string => (bytes ? ` (${formatBytes(bytes)})` : '')
  return (
    <div className="space-y-4 text-[13px] text-muted">
      {plan.now.length > 0 && (
        <Group title="Updated now">
          <ul className="mt-1 space-y-1">
            {plan.now.map((a) => (
              <li key={a.id}>
                <span className="text-text">{a.name}</span>
                {size(a.size)}
              </li>
            ))}
          </ul>
        </Group>
      )}
      {plan.reopen.length > 0 && (
        <Group title="Closed, updated and opened again">
          <p className="mt-1">
            These apps are open. When its turn comes, each ticked app is asked to quit through its tray icon, unless a job is running in it by then. Your
            answer is good for 60 minutes.
          </p>
          <ul className="mt-1">
            {plan.reopen.map((a) => (
              <li key={a.id}>
                <Checkbox
                  checked={ticked.includes(a.id)}
                  onChange={(on) => onTick(a.id, on)}
                  label={`${a.name}${size(a.size)}`}
                  hint={
                    (a.warning || a.port) && (
                      <>
                        {a.port && <span className="block">{portNote(a.port)}</span>}
                        {a.warning && <span className="block text-warn-text">{a.warning}</span>}
                      </>
                    )
                  }
                />
              </li>
            ))}
          </ul>
        </Group>
      )}
      {plan.alone.length > 0 && (
        <Group title="Left alone">
          <ul className="mt-1 space-y-1">
            {plan.alone.map((a) => (
              <li key={a.id}>
                <span className="text-text">{a.name}</span>: {a.reason}
              </li>
            ))}
          </ul>
        </Group>
      )}
      {plan.space.map((line) => (
        <p key={line} className="text-warn-text">
          {line}
        </p>
      ))}
    </div>
  )
}
