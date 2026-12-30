import { ArrowLeft } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { ForgetComputerSheet } from '../components/ForgetComputer'
import { LinkBanner } from '../components/LinkStatus'
import { Button, Field, IconButton, Input, Switch, TopBar } from '../components/ui'
import { cn, relativeTime } from '../lib/format'
import { isNative } from '../lib/native'
import { useAlerts } from '../stores/alerts'
import { useApp, type Theme } from '../stores/app'
import { useLink } from '../stores/link'
import { useUi } from '../stores/ui'

const THEMES: { value: Theme; label: string }[] = [
  { value: 'dark', label: 'Dark' },
  { value: 'light', label: 'Light' }
]

function Section({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <section className="space-y-5 rounded-2xl border border-border bg-panel p-4">
      <div>
        <h2 className="text-[13px] font-medium tracking-wide text-faint uppercase">{title}</h2>
        {hint && <p className="mt-0.5 text-[12px] text-faint">{hint}</p>}
      </div>
      {children}
    </section>
  )
}

function Notifications() {
  const prefs = useAlerts((s) => s.prefs)
  const permission = useAlerts((s) => s.permission)
  const unrestricted = useAlerts((s) => s.unrestricted)
  const backgroundError = useAlerts((s) => s.backgroundError)
  const setPrefs = useAlerts((s) => s.setPrefs)
  const test = useAlerts((s) => s.test)
  const openNotificationSettings = useAlerts((s) => s.openNotificationSettings)
  const openBatterySettings = useAlerts((s) => s.openBatterySettings)
  const refreshStatus = useAlerts((s) => s.refreshStatus)
  const problem = useAlerts((s) => s.problem)
  const last = useAlerts((s) => s.last)
  useEffect(() => void refreshStatus(), [refreshStatus])

  return (
    <Section title="Notifications" hint="While this app is open and connected you watch batches finish here, so those get no notification. A batch that finished while the phone was away, asleep or the app closed is announced when the app connects again.">
      <Field label="When a batch finishes" hint="One notification per batch, also for batches started on the computer" inline>
        <Switch checked={prefs.finished} onCheckedChange={(finished) => void setPrefs({ finished })} label="When a batch finishes" />
      </Field>
      {isNative && (
        <Field label="Stay connected in the background" hint="Needed for notifications while the app is in the background. Android shows a small ongoing notification for it. Swiping the app away from your recent apps ends it." inline>
          <Switch checked={prefs.background} disabled={!prefs.finished} onCheckedChange={(background) => void setPrefs({ background })} label="Stay connected in the background" />
        </Field>
      )}
      {prefs.finished && (permission === 'denied' || problem) && (
        <div className="space-y-2 rounded-lg border border-warn/40 bg-warn/10 p-3 text-[14px] text-warn-text">
          <p>{problem || "Notifications are turned off for RulZ Render in Android's settings."}</p>
          {isNative && (
            <Button size="sm" onClick={openNotificationSettings}>
              Open notification settings
            </Button>
          )}
        </div>
      )}
      {prefs.finished && isNative && !prefs.background && <p className="text-[13px] text-warn-text">Without the background connection, a batch that finishes while the app is closed is announced when you open it again.</p>}
      {backgroundError && <p className="text-[13px] text-danger-text">{backgroundError}</p>}
      {prefs.finished && isNative && prefs.background && unrestricted === false && (
        <div className="space-y-2 text-[13px] text-muted">
          <p>If notifications stop after the phone has been locked a while, let RulZ Render run without battery limits.</p>
          <Button size="sm" onClick={openBatterySettings}>
            Battery settings
          </Button>
        </div>
      )}
      {prefs.finished && (
        <Button size="sm" onClick={() => void test()}>
          Send a test notification
        </Button>
      )}
      {last && (
        <p className={cn('text-[12px]', last.error ? 'text-danger-text' : 'text-faint')}>
          Last notification: “{last.title}”, {relativeTime(last.at)}
          {last.error ? `, didn't show: ${last.error}` : '.'}
        </p>
      )}
    </Section>
  )
}

export function Settings() {
  const theme = useApp((s) => s.theme)
  const setTheme = useApp((s) => s.setTheme)
  const go = useUi((s) => s.go)
  const computers = useLink((s) => s.computers)
  const currentId = useLink((s) => s.currentId)
  const computer = computers.find((c) => c.id === currentId)
  const device = useLink((s) => s.device)
  const setDevice = useLink((s) => s.setDevice)
  const select = useLink((s) => s.select)
  const [forgetting, setForgetting] = useState(false)

  return (
    <div className="flex h-full flex-col">
      <TopBar>
        <IconButton label="Back" onClick={() => go('main')}>
          <ArrowLeft size={21} />
        </IconButton>
        <h1 className="flex-1 px-1 font-[family-name:var(--font-display)] text-[17px] font-semibold">Settings</h1>
      </TopBar>
      <div className="px-safe pb-safe min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-5 px-4 py-5">
          <Notifications />

          <Section title="This phone" hint="These are kept on this phone. The app never changes RulZ Render's settings on the computer.">
            <Field label="Look">
              <div className="flex flex-wrap gap-1.5">
                {THEMES.map((t) => (
                  <Button key={t.value} size="sm" aria-pressed={theme === t.value} variant={theme === t.value ? 'primary' : 'secondary'} onClick={() => void setTheme(t.value)}>
                    {t.label}
                  </Button>
                ))}
              </div>
            </Field>
            <Field label="This phone's name" hint="Shown on the computer when this phone connects">
              <Input aria-label="This phone's name" defaultValue={device} onBlur={(e) => e.target.value.trim() !== device && void setDevice(e.target.value)} />
            </Field>
            <Field label="Computer" hint={computer ? `${computer.name}, ${computer.host}:${computer.port}` : undefined}>
              <div className="flex flex-wrap gap-2">
                <Button onClick={() => select(null)}>Switch computer</Button>
                {computer && (
                  <Button variant="ghost" className="text-danger-text" onClick={() => setForgetting(true)}>
                    Forget this computer
                  </Button>
                )}
              </div>
            </Field>
            <p className="text-[12px] text-faint">RulZ Render for Android {__APP_VERSION__}</p>
          </Section>
        </div>
      </div>
      <LinkBanner className="mb-[calc(var(--safe-area-inset-bottom,0px)+8px)]" />
      <ForgetComputerSheet computer={forgetting && computer ? computer : null} onClose={() => setForgetting(false)} />
    </div>
  )
}
