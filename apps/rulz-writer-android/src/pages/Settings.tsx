import { ArrowLeft } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import type { Theme } from '@shared/types'
import type { PhoneModel } from '@shared/phone'
import { ModelPicker } from '../components/ModelPicker'
import { Button, Field, IconButton, Input, Sheet, Switch, TopBar } from '../components/ui'
import { ForgetComputerSheet } from '../components/WaitingTexts'
import { cn, errorMessage, formatNumber, relativeTime } from '../lib/format'
import { isNative } from '../lib/native'
import { GOAL_CHOICES } from '../lib/goals'
import { LINE_SPACINGS, TEXT_SIZES } from '../lib/readingPrefs'
import { link } from '../lib/remote'
import { copySizeLine, needsComputerLine } from '../lib/waiting'
import { useAlerts } from '../stores/alerts'
import { useApp } from '../stores/app'
import { useGoals } from '../stores/goals'
import { useLink } from '../stores/link'
import { useOffline } from '../stores/offline'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'

const THEMES: { value: Theme; label: string }[] = [
  { value: 'dark', label: 'Dark' },
  { value: 'light', label: 'Light' },
  { value: 'system', label: 'Same as phone' }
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

/** The model the open project writes with (the same setting as in the Writing page on the computer). */
function ProjectModel() {
  const project = useProject((s) => s.state?.project)
  // The project object is new on every event from the computer; only opening another project needs the list again.
  const folder = useProject((s) => s.state?.folder)
  const setModel = useProject((s) => s.setModel)
  // The models are the computer's: without it (or while its project is open from the copy) the list can't be read.
  const connected = useLink((s) => s.state.kind === 'connected')
  const fromCopy = useProject((s) => s.fromCopy)
  const reachable = connected && !fromCopy
  const [models, setModels] = useState<PhoneModel[] | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!folder || !reachable) return
    let live = true
    setError('')
    link.invoke('writing:models').then(
      (m) => live && setModels(m),
      (e) => live && setError(e instanceof Error ? e.message : String(e))
    )
    return () => {
      live = false
    }
  }, [folder, reachable])

  if (!project) return <p className="text-[14px] text-muted">Open a project to choose the model it writes with.</p>
  if (!reachable) return <p className="text-[14px] text-muted">{needsComputerLine('model')}</p>
  if (error) return <p className="text-[14px] text-danger">{error}</p>
  if (!models) return <p className="text-[14px] text-faint">Loading…</p>
  const sorted = [...models].sort((a, b) => Number(b.loaded) - Number(a.loaded) || a.name.localeCompare(b.name))
  return (
    <Field label={`Model for “${project.title}”`} hint="Models marked “ready” start right away. The others are loaded by the computer first.">
      <ModelPicker models={sorted} value={project.modelId} onChange={(id) => void setModel(id)} placeholder="The model that is active on the computer" />
    </Field>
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
    <Section title="Notifications" hint="When this app isn't on screen. While it's open, you see everything here anyway.">
      <Field label="When a job finishes" hint="Writing, adventure passages started on this phone, and Guided chapter plans and scenes" inline>
        <Switch checked={prefs.finished} onCheckedChange={(finished) => void setPrefs({ finished })} label="When a job finishes" />
      </Field>
      {isNative && (
        <Field label="Stay connected in the background" hint="Needed for notifications while the app is in the background. Android shows a small ongoing notification for it. While a job runs the phone stays awake, and for up to 10 minutes after the connection drops, which uses some battery. Guided jobs are followed only while their project is open. Swiping the app away from your recent apps ends it." inline>
          <Switch checked={prefs.background} disabled={!prefs.finished} onCheckedChange={(background) => void setPrefs({ background })} label="Stay connected in the background" />
        </Field>
      )}
      {prefs.finished && (permission === 'denied' || problem) && (
        <div className="space-y-2 rounded-lg border border-warn/40 bg-warn/10 p-3 text-[14px] text-warn-text">
          <p>{problem || "Notifications are turned off for RulZ Writer in Android's settings."}</p>
          {isNative && (
            <Button size="sm" onClick={openNotificationSettings}>
              Open notification settings
            </Button>
          )}
        </div>
      )}
      {prefs.finished && isNative && !prefs.background && <p className="text-[13px] text-warn">Without the background connection, notifications only come while the app is open or was just closed.</p>}
      {backgroundError && <p className="text-[13px] text-danger">{backgroundError}</p>}
      {prefs.finished && isNative && prefs.background && unrestricted === false && (
        <div className="space-y-2 text-[13px] text-muted">
          <p>If notifications stop after the phone has been locked a while, let RulZ Writer run without battery limits.</p>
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
        <p className={cn('text-[12px]', last.error ? 'text-danger' : 'text-faint')}>
          Last notification: “{last.title}”, {relativeTime(last.at)}
          {last.error ? `, didn't show: ${last.error}` : '.'}
        </p>
      )}
    </Section>
  )
}

function WritingGoal() {
  const goal = useGoals((s) => s.goal)
  const setGoal = useGoals((s) => s.setGoal)
  return (
    <Section title="Writing goal" hint="Counts the words you type in scenes on this phone, after the computer has saved them. Nothing is sent anywhere.">
      <Field label="Words a day">
        <div className="flex flex-wrap gap-1.5">
          {GOAL_CHOICES.map((g) => (
            <Button key={g} size="sm" variant={goal === g ? 'primary' : 'secondary'} aria-pressed={goal === g} onClick={() => void setGoal(g)}>
              {g === 0 ? 'Off' : formatNumber(g)}
            </Button>
          ))}
        </div>
      </Field>
    </Section>
  )
}

/** Whether projects opened on this phone are kept on it, how much room that takes, and deleting the copies. */
function OfflineCopies() {
  const enabled = useOffline((s) => s.enabled)
  const bytes = useOffline((s) => s.bytes)
  const setEnabled = useOffline((s) => s.setEnabled)
  const [asking, setAsking] = useState(false)
  const [deleting, setDeleting] = useState(false)
  useEffect(() => void useOffline.getState().measure().catch(() => undefined), [])

  const deleteCopies = async (): Promise<void> => {
    setDeleting(true)
    try {
      await useOffline.getState().deleteCopies()
      setAsking(false)
      toast.success('The copies were deleted.')
    } catch (e) {
      toast.error(errorMessage(e))
    } finally {
      setDeleting(false)
    }
  }

  return (
    <Section title="Offline">
      <Field label="Keep copies on this phone" hint="Projects you open are kept on this phone, so you can read and write without your computer." inline>
        <Switch checked={enabled} onCheckedChange={(on) => void setEnabled(on)} label="Keep copies on this phone" />
      </Field>
      <p className="text-[13px] text-muted">{copySizeLine(bytes)}</p>
      <Button size="sm" onClick={() => setAsking(true)}>
        Delete the copies
      </Button>
      <Sheet
        open={asking}
        onOpenChange={(o) => !deleting && setAsking(o)}
        title="Delete the copies?"
        footer={
          <>
            <Button disabled={deleting} onClick={() => setAsking(false)}>
              Cancel
            </Button>
            <Button variant="danger" disabled={deleting} onClick={() => void deleteCopies()}>
              Delete the copies
            </Button>
          </>
        }
      >
        <div className="space-y-3 px-4 pb-4">
          <p className="text-[15px] text-muted">This deletes the copies of your projects that this phone keeps, for every computer. The projects on your computer are not touched.</p>
          <p className="text-[15px] text-muted">Text you wrote that your computer has not received yet stays on this phone, and is sent when the computer answers.</p>
          <p className="text-[15px] text-muted">A project opens without your computer again after you have opened it once while the computer answers.</p>
        </div>
      </Sheet>
    </Section>
  )
}

export function Settings() {
  const theme = useApp((s) => s.theme)
  const setTheme = useApp((s) => s.setTheme)
  const textSize = useApp((s) => s.textSize)
  const setTextSize = useApp((s) => s.setTextSize)
  const lineSpacing = useApp((s) => s.lineSpacing)
  const setLineSpacing = useApp((s) => s.setLineSpacing)
  const back = useUi((s) => s.back)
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
        <IconButton label="Back" onClick={back}>
          <ArrowLeft size={21} />
        </IconButton>
        <h1 className="flex-1 px-1 font-[family-name:var(--font-display)] text-[17px] font-semibold">Settings</h1>
      </TopBar>
      <div className="px-safe pb-safe min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-5 px-4 py-5">
          <Section title={`On ${computer?.name ?? 'the computer'}`} hint="These change RulZ LLM Suite on the computer too.">
            <ProjectModel />
          </Section>

          <Notifications />

          <WritingGoal />

          <OfflineCopies />

          <Section title="This phone">
            <Field label="Look">
              <div className="flex flex-wrap gap-1.5">
                {THEMES.map((t) => (
                  <Button key={t.value} size="sm" variant={theme === t.value ? 'primary' : 'secondary'} aria-pressed={theme === t.value} onClick={() => void setTheme(t.value)}>
                    {t.label}
                  </Button>
                ))}
              </div>
            </Field>
            <Field label="Text size" hint="For writing and reading. Menus keep their size.">
              <div className="flex flex-wrap gap-1.5">
                {TEXT_SIZES.map((t) => (
                  <Button key={t.value} size="sm" variant={textSize === t.value ? 'primary' : 'secondary'} aria-pressed={textSize === t.value} onClick={() => void setTextSize(t.value)}>
                    {t.label}
                  </Button>
                ))}
              </div>
            </Field>
            <Field label="Line spacing">
              <div className="flex flex-wrap gap-1.5">
                {LINE_SPACINGS.map((t) => (
                  <Button key={t.value} size="sm" variant={lineSpacing === t.value ? 'primary' : 'secondary'} aria-pressed={lineSpacing === t.value} onClick={() => void setLineSpacing(t.value)}>
                    {t.label}
                  </Button>
                ))}
              </div>
            </Field>
            <Field label="This phone's name" hint="Shown on the computer when this phone connects">
              <Input aria-label="This phone's name" defaultValue={device} onBlur={(e) => e.target.value.trim() !== device && void setDevice(e.target.value)} />
            </Field>
            <Field label="Computer" hint={computer ? `${computer.host}:${computer.port}` : undefined}>
              <div className="flex flex-wrap gap-2">
                <Button onClick={() => select(null)}>Switch computer</Button>
                {computer && (
                  <Button variant="ghost" className="text-danger" onClick={() => setForgetting(true)}>
                    Forget this computer
                  </Button>
                )}
              </div>
            </Field>
            <p className="text-[12px] text-faint">RulZ Writer for Android {__APP_VERSION__}</p>
          </Section>
          <ForgetComputerSheet computer={forgetting ? (computer ?? null) : null} onClose={() => setForgetting(false)} />
        </div>
      </div>
    </div>
  )
}
