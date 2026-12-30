import { AlertTriangle, CheckCircle2, CircleDashed, ExternalLink, FolderOpen } from 'lucide-react'
import { useEffect, useId, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from 'react'
import { jobAppOn, jobNotificationsOn, JOB_APPS, appNameOf } from '@shared/jobNews'
import { acceleratorFromKey, acceleratorLabel } from '@shared/accelerator'
import type { AppInfo, GitHubLimitStatus, GitHubTokenStatus, KeyName, KeyResult, KeysStatus, KeyStatus } from '@shared/ipc'
import { workflowsOn } from '@shared/flow/settings'
import { moneyWarningOn } from '@shared/rentals'
import { TRAY_MEMORY_MB } from '@shared/tray'
import { NOTIFY_HINT, NOTIFY_LABEL, mutedAfter } from '../lib/jobNews'
import { idleWarningHint, idleWarningOn, moneyWarningHint } from '../lib/rentals'
import { errorMessage, invoke } from '../lib/api'
import { act, openLink, useApps } from '../stores/apps'
import { RequirementList } from './Requirements'
import { ThemeCard } from './ThemeChooser'
import { Button, Dialog, Switch } from './ui'

export function SettingsDialog({ onClose }: { onClose: () => void }) {
  const settings = useApps((s) => s.settings)
  const update = useApps((s) => s.updateSettings)
  const theme = useApps((s) => s.theme)
  const hasHistory = useApps((s) => s.apps.some((v) => v.lastUsed !== null))
  const setTheme = useApps((s) => s.setTheme)
  const [info, setInfo] = useState<AppInfo | null>(null)
  const [root, setRoot] = useState(settings?.installRoot ?? '')
  const pendingRoot = useRef<string | null>(null)
  const rootId = useId()

  useEffect(() => void invoke('app:info').then(setInfo), [])
  if (!settings) return null

  const saveRoot = () => {
    const trimmed = root.trim()
    if (!trimmed || trimmed === useApps.getState().settings?.installRoot || trimmed === pendingRoot.current) return
    pendingRoot.current = trimmed
    void act(() => update({ installRoot: trimmed })).finally(() => {
      if (pendingRoot.current === trimmed) pendingRoot.current = null
    })
  }
  const close = () => {
    saveRoot()
    onClose()
  }

  return (
    <Dialog open onOpenChange={(o) => !o && close()} title="Settings" className="w-[600px]" footer={<Button onClick={close}>Done</Button>}>
      <div className="space-y-6">
        <section>
          <h3 className="mb-2 text-xs font-medium tracking-wide text-faint uppercase">Appearance</h3>
          <div className="grid grid-cols-2 gap-3">
            <ThemeCard theme="dark" label="Dark" selected={theme === 'dark'} onPick={(t) => void act(() => setTheme(t))} />
            <ThemeCard theme="light" label="Light" selected={theme === 'light'} onPick={(t) => void act(() => setTheme(t))} />
          </div>
        </section>

        <section>
          <label htmlFor={rootId} className="mb-1.5 block text-xs font-medium tracking-wide text-faint uppercase">Default install folder</label>
          <div className="flex gap-2">
            <input
              id={rootId}
              value={root}
              onChange={(e) => setRoot(e.target.value)}
              onBlur={saveRoot}
              spellCheck={false}
              className="h-9 min-w-0 flex-1 rounded-lg border border-border bg-panel-2 px-3 text-[13px] outline-none focus:border-accent"
            />
            <Button
              onClick={async () => {
                const dir = await invoke('dialog:pickFolder', { title: 'Default install folder', defaultPath: root })
                if (dir) {
                  setRoot(dir)
                  await act(() => update({ installRoot: dir }))
                }
              }}
            >
              <FolderOpen className="size-4" /> Browse
            </Button>
          </div>
          <p className="mt-1.5 text-xs text-faint">Each app gets its own folder inside it. You can still pick another place when installing.</p>
        </section>

        <section className="space-y-3">
          <Toggle
            label="Check for updates when the launcher starts"
            checked={settings.checkUpdatesOnStart}
            onChange={(v) => void act(() => update({ checkUpdatesOnStart: v }))}
          />
          <Toggle
            label={settings.trayMode ? 'Hide the launcher when an app is opened' : 'Close the launcher when an app is opened'}
            hint="Applies to the Launch button; stays open while something is installing."
            checked={settings.closeOnLaunch}
            onChange={(v) => void act(() => update({ closeOnLaunch: v }))}
          />
          <Toggle
            label="Keep the launcher in the tray"
            hint={`Closing the window keeps the launcher running next to the clock, where its menu starts your apps. Uses about ${TRAY_MEMORY_MB} MB of memory while it runs.`}
            checked={settings.trayMode === true}
            onChange={(v) => void act(() => update({ trayMode: v }))}
          />
          {settings.trayMode === true && (
            <Toggle
              label="Start with Windows"
              hint="Starts the launcher in the tray when you sign in, so the quick-launch shortcut works right away."
              checked={settings.startWithWindows === true}
              onChange={(v) => void act(() => update({ startWithWindows: v }))}
            />
          )}
          <Toggle
            label="Warn about idle rentals"
            hint={settings.trayMode === true ? idleWarningHint() : `${idleWarningHint()} Needs the launcher in the tray: turn that on first.`}
            checked={idleWarningOn(settings.warnIdleRentals)}
            disabled={settings.trayMode !== true}
            onChange={(v) => void act(() => update({ warnIdleRentals: v }))}
          />
          <Toggle
            label="Warn about money on vast.ai"
            hint={settings.trayMode === true ? moneyWarningHint() : `${moneyWarningHint()} Needs the launcher in the tray: turn that on first.`}
            checked={moneyWarningOn(settings)}
            disabled={settings.trayMode !== true}
            onChange={(v) => void act(() => update({ warnVastMoney: v }))}
          />
          <Toggle
            label="Keep this PC awake while an app is working"
            hint="Windows does not go to sleep by itself while an app reports a job. Works while the launcher is open or in the tray, for the AI, Music and LLM Trainers, Trainer Optimizer, Model Library, Huggingface Manager and Image Crawler. Runs on vast.ai and waiting queues do not count."
            checked={settings.keepAwakeWhileBusy !== false}
            onChange={(v) => void act(() => update({ keepAwakeWhileBusy: v }))}
          />
          <JobNotifications />
          <ShortcutField value={settings.quickLaunchKey ?? null} onSave={(key) => update({ quickLaunchKey: key })} />
          <Toggle
            label="Workflows"
            hint="Shows the Workflows button, which opens the Workflows window of RulZ AI Studio: one workflow collects pictures, prepares and captions them, trains a LoRA and tests it. Off: only the button is hidden, a workflow that runs goes on."
            checked={workflowsOn(settings.workflowsPreview)}
            onChange={(v) => void act(() => update({ workflowsPreview: v }))}
          />
          <Toggle
            label="Get the latest READMEs and screenshots from GitHub"
            hint="Changed ones are downloaded and kept, so no launcher update is needed. Off: show the copies that came with the launcher."
            checked={settings.liveReadme}
            onChange={(v) => void act(() => update({ liveReadme: v }))}
          />
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-sm">Launch history</div>
              <div className="text-xs text-faint">Recently used is kept on this PC. Clearing it does not change your own order.</div>
            </div>
            <Button disabled={!hasHistory} onClick={() => void act(() => invoke('usage:clear'))}>
              Clear launch history
            </Button>
          </div>
        </section>

        <GitHubTokenField />

        <KeysSection />

        <section>
          <h3 className="mb-2 text-xs font-medium tracking-wide text-faint uppercase">Tools on this PC</h3>
          <RequirementList refs={[{ id: 'python' }, { id: 'git' }, { id: 'ffmpeg' }, { id: 'nvidia' }, { id: 'dotnet-fx' }]} />
        </section>

        {info && (
          <p className="border-t border-border pt-3 text-xs text-faint">
            RulZ AI Tools Suite {info.version} · data in {info.userData}
          </p>
        )}
      </div>
    </Dialog>
  )
}

/**
 * The quick-launch shortcut: press the combination in the field to set it. A lone modifier waits for the rest; Esc and
 * Tab without a modifier keep their meaning (close the dialog, move on). An error from saving (another program has
 * the combination) or from start-up (the saved one could not be registered) shows under it.
 */
function ShortcutField({ value, onSave }: { value: string | null; onSave: (key: string | null) => Promise<void> }) {
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    void invoke('quick:status').then(
      (s) => setError(s.error),
      () => undefined
    )
  }, [])

  const save = (key: string | null): void => {
    setSaving(true)
    setError(null)
    void onSave(key)
      .catch((e: unknown) => setError(errorMessage(e)))
      .finally(() => setSaving(false))
  }

  const onKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>): void => {
    const plain = !e.ctrlKey && !e.altKey && !e.metaKey
    if (plain && (e.key === 'Escape' || e.key === 'Tab')) return
    e.preventDefault()
    e.stopPropagation()
    if (saving || e.repeat) return
    const r = acceleratorFromKey(e)
    // The saved one again only after it failed (another try at registering it).
    if (r.kind !== 'ok' || (r.accelerator === value && !error)) return
    save(r.accelerator)
  }

  return (
    <div>
      <div className="flex items-center justify-between gap-4">
        <div>
          <div className="text-sm">Quick-launch shortcut</div>
          <div className="text-xs text-faint">Opens a search box from any program: type, then press Enter to start the app. Suggested: Ctrl+Alt+Space.</div>
        </div>
        <div className="flex shrink-0 gap-2">
          <input
            readOnly
            value={value ? acceleratorLabel(value) : ''}
            onKeyDown={onKeyDown}
            placeholder="Press a key combination"
            aria-label="Quick-launch shortcut"
            spellCheck={false}
            className="h-9 w-[190px] rounded-lg border border-border bg-panel-2 px-3 text-[13px] caret-transparent outline-none placeholder:text-faint focus:border-accent"
          />
          <Button disabled={!value || saving} onClick={() => save(null)}>
            Clear
          </Button>
        </div>
      </div>
      {error && <p className="mt-1.5 text-xs text-danger-text">{error}</p>}
    </div>
  )
}

/** "Using octo's token · 4,990 of 5,000 requests left this hour, resets at 14:05" */
function limitLine(l: GitHubLimitStatus): string {
  const who = !l.authenticated ? 'No token' : l.login ? `Using ${l.login}'s token` : 'Using the saved token'
  const time = new Date(l.resetAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  return `${who} · ${l.remaining.toLocaleString()} of ${l.limit.toLocaleString()} requests left this hour, resets at ${time}`
}

/**
 * The optional GitHub token. It is pasted here and handed to the main process, which checks it with GitHub and keeps
 * it encrypted; it never comes back, so the field is never filled from it. Check asks GitHub how many requests are left.
 */
function GitHubTokenField() {
  const [value, setValue] = useState('')
  const [status, setStatus] = useState<GitHubTokenStatus | null>(null)
  const [limit, setLimit] = useState<GitHubLimitStatus | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  /** Set at once (busy only shows after a render): an Enter and a click in quick succession start one action, not two. */
  const running = useRef(false)

  const readStatus = (): Promise<void> =>
    invoke('github:tokenStatus').then(
      (s) => setStatus(s),
      () => undefined
    )
  useEffect(() => {
    void readStatus()
  }, [])

  /** Asks for the figures; a Check can find that GitHub rejects the saved token, so the status is read again after. */
  const check = async (): Promise<void> => {
    setLimit(null)
    try {
      setLimit(await invoke('github:test'))
    } finally {
      await readStatus()
    }
  }

  /** Save, Check and Remove: one at a time. */
  const run = (task: () => Promise<void>): void => {
    if (running.current) return
    running.current = true
    setBusy(true)
    setError(null)
    setNote(null)
    void task()
      .catch((e: unknown) => setError(errorMessage(e)))
      .finally(() => {
        running.current = false
        setBusy(false)
      })
  }

  const save = (): void => {
    if (!value.trim()) return
    setConfirming(false)
    run(async () => {
      // The figures shown are the old token's (or none's): gone at once, also when the new one can't be checked.
      setLimit(null)
      const result = await invoke('github:setToken', value)
      setValue('')
      setStatus(result)
      // GitHub couldn't be reached just now: a Check would only wait as long again.
      if (result.unchecked) {
        setNote("Saved. GitHub couldn't be reached to check it.")
        return
      }
      try {
        await check()
      } catch (e) {
        // The token was saved all the same.
        setNote('Saved.')
        throw e
      }
    })
  }

  const remove = (): void => {
    setConfirming(false)
    run(async () => {
      setStatus(await invoke('github:setToken', null))
      setLimit(null)
    })
  }

  const saved = status?.saved === true
  // An unreadable saved token can be removed too (pasting a new one replaces it as well).
  const removable = saved || status?.unreadable === true

  return (
    <section>
      <h3 className="mb-2 text-xs font-medium tracking-wide text-faint uppercase">GitHub</h3>
      <div className="flex gap-2">
        <input
          type="password"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== 'Enter') return
            e.preventDefault()
            if (!e.repeat) save()
          }}
          placeholder={saved ? 'A token is saved. Paste a new one to replace it' : 'Paste a GitHub token'}
          aria-label="GitHub token"
          autoComplete="off"
          spellCheck={false}
          className="h-9 min-w-0 flex-1 rounded-lg border border-border bg-panel-2 px-3 text-[13px] outline-none placeholder:text-faint focus:border-accent"
        />
        <Button disabled={!value.trim() || busy} onClick={save}>
          Save
        </Button>
        <Button disabled={busy} onClick={() => run(check)}>
          Check
        </Button>
        {/* (one that can't be read is of no use any more: no question for that) */}
        <Button disabled={!removable || busy || confirming} onClick={saved ? () => setConfirming(true) : remove}>
          Remove
        </Button>
      </div>
      {confirming && saved && (
        <div className="mt-2 rounded-lg border border-border bg-panel-2 px-3 py-2.5 text-xs">
          <p className="text-text">Remove the saved GitHub token from this PC?</p>
          <p className="mt-0.5 text-muted">The launcher cannot show it to you again. To use one later, paste it again or create a new one.</p>
          <div className="mt-2 flex justify-end gap-2">
            <Button size="sm" variant="ghost" autoFocus disabled={busy} onClick={() => setConfirming(false)}>
              Cancel
            </Button>
            <Button size="sm" variant="danger" disabled={busy} onClick={remove}>
              Remove
            </Button>
          </div>
        </div>
      )}
      <p className="mt-1.5 text-xs text-faint">
        Optional. Without a token the launcher can ask GitHub 60 times an hour; with one, 5,000. A token with read-only access
        to public repositories is enough. It is kept encrypted on this PC.{' '}
        <button
          className="inline-flex cursor-pointer items-center gap-1 text-link hover:underline"
          onClick={() => openLink('https://github.com/settings/personal-access-tokens/new')}
        >
          Create a token on GitHub <ExternalLink className="size-3" />
        </button>
      </p>
      {status?.unreadable && (
        <p className="mt-1.5 text-xs text-danger-text">{"The saved token couldn't be read on this PC. Paste it again."}</p>
      )}
      {status?.rejected && (
        <p className="mt-1.5 text-xs text-danger-text">
          GitHub rejected the saved token (expired or revoked), so the launcher is working without it. Paste a new one.
        </p>
      )}
      {note && <p className="mt-1.5 text-xs text-faint">{note}</p>}
      {error && <p className="mt-1.5 text-xs text-danger-text">{error}</p>}
      {limit &&<p className="mt-1.5 text-xs text-faint">{limitLine(limit)}</p>}
    </section>
  )
}

/** Settings' Keys rows: what each key is for, and who else uses its file (said before Remove). */
const KEY_ROWS: { name: KeyName; title: string; shared: string }[] = [
  {
    name: 'hf',
    title: 'Hugging Face token',
    shared: 'The file is shared: hf auth login and the other RulZ apps use the same one, so they lose the token too.'
  },
  {
    name: 'vast',
    title: 'vast.ai API key',
    shared: 'The file is shared: the vastai CLI and the RulZ apps use the same one, so they lose the key too.'
  },
  {
    name: 'civitai',
    title: 'Civitai token',
    shared: 'The file is shared: the RulZ AI Trainer uses the same one, so it loses the token too.'
  }
]

/**
 * The Hugging Face, vast.ai and Civitai keys, saved as the plain files the apps read. A key is typed here and handed to
 * the main process; it never comes back, so the fields are never filled from it.
 */
function KeysSection() {
  const [status, setStatus] = useState<KeysStatus | null>(null)
  const [error, setError] = useState<string | null>(null)

  /** Counts the status reads: only the latest one's answer is shown (an older, slower one can't overwrite it). */
  const reads = useRef(0)

  const read = (): Promise<void> => {
    const id = ++reads.current
    return invoke('keys:status').then(
      (s) => {
        if (id !== reads.current) return
        setStatus(s)
        setError(null)
      },
      () => {
        if (id === reads.current) setError("The keys couldn't be read.")
      }
    )
  }
  useEffect(() => {
    void read()
  }, [])

  return (
    <section>
      <h3 className="mb-2 text-xs font-medium tracking-wide text-faint uppercase">Keys</h3>
      <p className="mb-3 text-xs text-faint">
        Keys are saved as plain files in your user profile, where the apps and their tools read them. A key set in the
        environment wins and can&apos;t be removed here.
      </p>
      {error && <p className="mb-3 text-xs text-danger-text">{error}</p>}
      <div className="space-y-4">
        {KEY_ROWS.map((row) => (
          <KeyField key={row.name} row={row} status={status?.[row.name] ?? null} onChanged={read} />
        ))}
      </div>
    </section>
  )
}

function KeyField({
  row,
  status,
  onChanged
}: {
  row: (typeof KEY_ROWS)[number]
  status: KeyStatus | null
  onChanged: () => Promise<void>
}) {
  const [value, setValue] = useState('')
  const [result, setResult] = useState<KeyResult | null>(null)
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  /** Set at once (busy only shows after a render): an Enter and a click in quick succession start one action, not two. */
  const running = useRef(false)

  const run = (task: () => Promise<KeyResult>): void => {
    if (running.current) return
    running.current = true
    setBusy(true)
    setResult(null)
    void task()
      .then(setResult, () => setResult({ ok: false, message: 'That did not work. Try again.' }))
      .then(onChanged)
      .finally(() => {
        running.current = false
        setBusy(false)
      })
  }

  const save = (): void => {
    // (while a save or removal runs the field and buttons are off; this also stops an Enter that comes before that render)
    if (!value.trim() || running.current) return
    const typed = value
    // The field is emptied at once, whatever the answer.
    setValue('')
    setConfirming(false)
    run(() => invoke('keys:save', row.name, typed))
  }

  const remove = (): void => {
    if (running.current) return
    setConfirming(false)
    run(() => invoke('keys:clear', row.name))
  }

  // Only the saved file can be removed here: the old ~/.vast_api_key (named in the status line) is never deleted.
  const removable = status?.from === 'saved'
  // The line without its "<title>: " start (the title and Set / Not set already stand there), and nothing for "not set".
  const line = status?.line ?? ''
  const short = line.startsWith(`${row.title}: `) ? line.slice(row.title.length + 2) : line
  const detail = short === 'not set' ? '' : short

  return (
    <div>
      <div className="text-sm">{row.title}</div>
      <div className="mt-0.5 flex items-start gap-1.5 text-xs">
        {!status ? (
          <span className="text-faint">Checking…</span>
        ) : (
          <>
            {status.set ? (
              <CheckCircle2 className="mt-px size-3.5 shrink-0 text-ok" />
            ) : (
              <CircleDashed className="mt-px size-3.5 shrink-0 text-faint" />
            )}
            <span>
              <span className={status.set ? 'text-ok-text' : 'text-faint'}>{status.set ? 'Set' : 'Not set'}</span>
              {detail && <span className="text-faint"> · {detail}</span>}
            </span>
          </>
        )}
      </div>
      {status?.warning && (
        <div className="mt-1 flex items-start gap-1.5 text-xs text-warn-text">
          <AlertTriangle className="mt-px size-3.5 shrink-0" />
          <span>{status.warning}</span>
        </div>
      )}
      <div className="mt-2 flex gap-2">
        <input
          type="password"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== 'Enter') return
            e.preventDefault()
            if (!e.repeat) save()
          }}
          placeholder={status?.set ? 'Paste a new one to replace it' : `Paste a ${row.title}`}
          aria-label={row.title}
          disabled={busy}
          autoComplete="off"
          spellCheck={false}
          className="h-9 min-w-0 flex-1 rounded-lg border border-border bg-panel-2 px-3 text-[13px] outline-none placeholder:text-faint focus:border-accent disabled:cursor-not-allowed disabled:opacity-45"
        />
        <Button disabled={!value.trim() || busy} onClick={save}>
          Save
        </Button>
        {removable && (
          <Button disabled={busy || confirming} onClick={() => setConfirming(true)}>
            Remove
          </Button>
        )}
      </div>
      {confirming && removable && (
        <div className="mt-2 rounded-lg border border-border bg-panel-2 px-3 py-2.5 text-xs">
          <p className="text-text">Remove the saved {row.title} from this PC?</p>
          <p className="mt-0.5 text-muted">{row.shared}</p>
          <div className="mt-2 flex justify-end gap-2">
            <Button size="sm" variant="ghost" autoFocus disabled={busy} onClick={() => setConfirming(false)}>
              Cancel
            </Button>
            <Button size="sm" variant="danger" disabled={busy} onClick={remove}>
              Remove
            </Button>
          </div>
        </div>
      )}
      {result && <p className={`mt-1.5 text-xs ${result.ok ? 'text-faint' : 'text-danger-text'}`}>{result.message}</p>}
    </div>
  )
}

function Toggle({
  label,
  hint,
  checked,
  onChange,
  disabled
}: {
  label: string
  hint?: string
  checked: boolean
  onChange: (v: boolean) => void
  disabled?: boolean
}) {
  return (
    // A label: a click on the words turns the switch too, as in the install dialog.
    <label className={`flex items-center justify-between gap-4 ${disabled ? 'cursor-not-allowed' : 'cursor-pointer'}`}>
      <div>
        {/* Only the label is dimmed: the hint can say why the switch is off, and that must stay readable. */}
        <div className={disabled ? 'text-sm opacity-60' : 'text-sm'}>{label}</div>
        {hint && <div className="text-xs text-faint">{hint}</div>}
      </div>
      <Switch checked={checked} onChange={onChange} disabled={disabled} aria-label={label} />
    </label>
  )
}

/** "Notify me when a job ends", one switch per app that writes job notes, and a test button. */
function JobNotifications() {
  const settings = useApps((s) => s.settings)
  const update = useApps((s) => s.updateSettings)
  const [busy, setBusy] = useState(false)
  const [answer, setAnswer] = useState<{ ok: boolean; message: string } | null>(null)
  if (!settings) return null
  const on = jobNotificationsOn(settings)
  const test = async (): Promise<void> => {
    setBusy(true)
    try {
      setAnswer(await invoke('jobnews:test'))
    } catch (e) {
      setAnswer({ ok: false, message: errorMessage(e) })
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="space-y-3">
      <Toggle label={NOTIFY_LABEL} hint={NOTIFY_HINT} checked={on} onChange={(v) => void act(() => update({ jobNotifications: v }))} />
      <div className="space-y-2.5 border-l border-border pl-4">
        {JOB_APPS.map((id) => (
          <Toggle
            key={id}
            label={appNameOf(id)}
            checked={jobAppOn({ jobNotifications: true, jobNotificationsOff: settings.jobNotificationsOff }, id)}
            disabled={!on}
            onChange={(v) => void act(() => update({ jobNotificationsOff: mutedAfter(useApps.getState().settings?.jobNotificationsOff, id, v) }))}
          />
        ))}
      </div>
      <div className="flex items-center gap-3">
        <Button disabled={busy} onClick={() => void test()}>
          Send a test notification
        </Button>
        {answer && <span className={`text-xs ${answer.ok ? 'text-faint' : 'text-danger-text'}`}>{answer.message}</span>}
      </div>
    </div>
  )
}
