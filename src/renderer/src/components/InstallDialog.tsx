import { AlertTriangle, ArrowRight, BookOpen, FolderOpen, Info, Wand2 } from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'
import { toast } from 'sonner'
import { refFor, statusFor } from '@shared/requirements'
import type { SpaceWarning } from '@shared/space'
import type { AppView, InstallOptions, RequirementStatus } from '@shared/types'
import { missingNeeded } from '@shared/worksWith'
import { errorMessage, invoke } from '../lib/api'
import { formatBytes } from '../lib/format'
import { act, useApps } from '../stores/apps'
import { RequirementList } from './Requirements'
import { Button, Checkbox, Dialog } from './ui'

/** How long the folder must be left alone before its drive is asked about. */
const SPACE_DELAY_MS = 400

export function InstallDialog({
  view,
  onClose,
  onOpenApp
}: {
  view: AppView | null
  onClose: () => void
  /** Closes nothing itself: the caller closes this dialog and opens the other app's page. */
  onOpenApp: (id: string) => void
}) {
  const [opts, setOpts] = useState<InstallOptions | null>(null)
  const [busy, setBusy] = useState(false)
  const [force, setForce] = useState(false)
  const dirId = useId()
  const requirements = useApps((s) => s.requirements)
  const allApps = useApps((s) => s.apps)
  const app = view?.app
  const appId = app?.id
  const shownId = useRef(appId)
  shownId.current = appId
  const [space, setSpace] = useState<{ appId: string; warnings: SpaceWarning[] } | null>(null)
  /** The app that `opts` were made for, and the one whose drives were asked about since the dialog opened. */
  const optsFor = useRef<string | undefined>(undefined)
  const spaceAsked = useRef<string | undefined>(undefined)

  // Keyed on the id: every app list update brings new objects, which mustn't reset what the user chose.
  useEffect(() => {
    optsFor.current = undefined
    spaceAsked.current = undefined
    setSpace(null)
    const current = appId ? useApps.getState().apps.find((a) => a.app.id === appId)?.app : undefined
    if (!current) return
    let alive = true
    setOpts(null)
    setForce(false)
    setBusy(false)
    void invoke('apps:defaultDir', current.id).then(
      (dir) => {
        if (!alive) return
        optsFor.current = current.id
        setOpts({
          dir,
          desktopShortcut: true,
          startMenuShortcut: true,
          components: (current.components ?? []).filter((c) => c.default).map((c) => c.id),
          launchAfter: true,
          installPrerequisites: true
        })
      },
      (e) => {
        if (!alive) return
        toast.error(errorMessage(e))
        onClose()
      }
    )
    return () => {
      alive = false
    }
  }, [appId])

  // Whether the drives have room for the chosen folder: at once when the dialog opens, then when the typing pauses.
  // The last answer stays until the next one is there, so the dialog does not jump.
  const dir = opts?.dir
  useEffect(() => {
    if (!appId || dir === undefined || optsFor.current !== appId) return
    let alive = true
    const timer = setTimeout(
      () => {
        spaceAsked.current = appId
        void invoke('apps:space', [{ appId, dir }]).then(
          (warnings) => alive && setSpace({ appId, warnings }),
          () => alive && setSpace(null)
        )
      },
      spaceAsked.current === appId ? SPACE_DELAY_MS : 0
    )
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [appId, dir])

  if (!view || !app) return null
  const spaceShown = space?.appId === app.id ? space.warnings : []
  // Required prerequisites that aren't installed: winget can do some, the rest need the guide.
  const missing = app.requirements
    .filter((r) => !r.optional)
    .map((r) => statusFor(r, requirements.find((s) => s.id === r.id)))
    .filter((s) => s && !s.ok) as RequirementStatus[]
  const automatic = missing.filter((s) => s.canInstall)
  const manual = missing.filter((s) => !s.canInstall || (opts && !opts.installPrerequisites))
  const blocked = manual.length > 0 && !force
  const patch = (p: Partial<InstallOptions>): void => setOpts((o) => (o ? { ...o, ...p } : o))
  // Other apps this one cannot work without: only a warning, installing is never held back or done for them.
  const needed = missingNeeded(app, allApps)

  const install = async (): Promise<void> => {
    if (!opts) return
    setBusy(true)
    await act(async () => {
      await invoke('apps:install', app.id, opts)
      // (the dialog may show another app by now: a start can wait for the search for existing installs)
      if (shownId.current === app.id) onClose()
    })
    if (shownId.current === app.id) setBusy(false)
  }

  const kindNote =
    app.install.kind === 'source'
      ? 'Downloads the source from GitHub and runs its setup.'
      : app.install.kind === 'installer'
        ? 'Downloads the setup program and installs it silently.'
        : 'Downloads the portable release and unpacks it.'

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={`Install ${app.name}`}
      description={
        <>
          {view.latest ? `${view.latest.label}` : 'Latest version'}
          {view.latest?.downloadSize ? ` · ${formatBytes(view.latest.downloadSize)} download` : ''}
          {' · '}
          {kindNote}
        </>
      }
      className="w-[580px]"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" disabled={!opts || busy || blocked} onClick={() => void install()}>
            Install{view.latest ? ` ${view.latest.label}` : ''}
          </Button>
        </>
      }
    >
      {opts && (
        <div className="space-y-5">
          {needed.length > 0 && (
            <div className="space-y-3 rounded-lg border border-warn/25 bg-warn/[0.07] px-3 py-2.5 text-[13px] text-warn-text">
              {needed.map((n) => (
                <div key={n.app.id} className="space-y-2">
                  <p className="flex gap-2">
                    <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                    <span>
                      {app.name} needs {n.app.name}, which is not installed yet. Installing {app.name} does not install it.
                    </span>
                  </p>
                  <div className="pl-6">
                    <Button size="sm" disabled={busy} onClick={() => onOpenApp(n.app.id)}>
                      <ArrowRight className="size-3.5" /> Open the page of {n.app.name}
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          )}

          <section>
            <label htmlFor={dirId} className="mb-1.5 block text-xs font-medium tracking-wide text-faint uppercase">Install location</label>
            <div className="flex gap-2">
              <input
                id={dirId}
                value={opts.dir}
                onChange={(e) => patch({ dir: e.target.value })}
                spellCheck={false}
                className="h-9 min-w-0 flex-1 rounded-lg border border-border bg-panel-2 px-3 text-[13px] outline-none focus:border-accent"
              />
              <Button
                onClick={async () => {
                  const dir = await invoke('dialog:pickFolder', { title: 'Install folder', defaultPath: opts.dir })
                  if (dir) patch({ dir })
                }}
              >
                <FolderOpen className="size-4" /> Browse
              </Button>
            </div>
            <p className="mt-1.5 text-xs text-faint">The folder must be empty or not exist yet.</p>
            <div aria-live="polite">
              {spaceShown.map((w) =>
                w.level === 'unknown' ? (
                  <p key={w.drive} className="mt-1.5 text-xs text-faint">
                    {w.text}
                  </p>
                ) : (
                  <p
                    key={w.drive}
                    className={`mt-2 flex gap-2 rounded-lg border px-3 py-2.5 text-[13px] ${
                      w.level === 'danger' ? 'border-danger/25 bg-danger/[0.07] text-danger-text' : 'border-warn/25 bg-warn/[0.07] text-warn-text'
                    }`}
                  >
                    <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                    <span>{w.text}</span>
                  </p>
                )
              )}
            </div>
          </section>

          <section>
            <h3 className="mb-1 text-xs font-medium tracking-wide text-faint uppercase">Shortcuts</h3>
            <Checkbox checked={opts.desktopShortcut} onChange={(v) => patch({ desktopShortcut: v })} label="Desktop shortcut" />
            <Checkbox
              checked={opts.startMenuShortcut}
              onChange={(v) => patch({ startMenuShortcut: v })}
              label="Start Menu shortcut"
              hint="In the RulZ AI Tools Suite folder"
            />
          </section>

          {!!app.components?.length && (
            <section>
              <h3 className="mb-1 text-xs font-medium tracking-wide text-faint uppercase">Optional components</h3>
              {app.components.map((c) => (
                <Checkbox
                  key={c.id}
                  checked={opts.components.includes(c.id)}
                  onChange={(v) =>
                    patch({ components: v ? [...opts.components, c.id] : opts.components.filter((x) => x !== c.id) })
                  }
                  label={
                    <>
                      {c.label}
                      {c.sizeHint && <span className="text-faint"> · {c.sizeHint}</span>}
                    </>
                  }
                  hint={c.description}
                />
              ))}
            </section>
          )}

          {app.requirements.length > 0 && (
            <section>
              <h3 className="mb-2 text-xs font-medium tracking-wide text-faint uppercase">Requirements</h3>
              <RequirementList refs={app.requirements} />
              {automatic.length > 0 && (
                <div className="mt-3 rounded-lg border border-accent/30 bg-accent-soft px-3 py-2.5 text-[13px]">
                  <Checkbox
                    checked={opts.installPrerequisites}
                    onChange={(v) => patch({ installPrerequisites: v })}
                    label={
                      <span className="flex items-center gap-1.5">
                        <Wand2 className="size-3.5 text-accent-text" />
                        Install {automatic.map((s) => s.label).join(' and ')} automatically first
                      </span>
                    }
                    // (muted, not the usual faint: on the red wash that is 4.35:1 in the light theme)
                    hint={<span className="text-muted">With winget, before the app. Windows may ask for permission.</span>}
                  />
                </div>
              )}
              {manual.length > 0 && (
                <div className="mt-3 space-y-2 rounded-lg border border-warn/25 bg-warn/[0.07] px-3 py-2.5 text-[13px] text-warn-text">
                  <p className="flex gap-2">
                    <AlertTriangle className="mt-0.5 size-4 shrink-0" />
                    <span>
                      {manual.map((s) => s.label).join(' and ')} {manual.length > 1 ? 'need' : 'needs'} to be installed
                      by hand first. The steps walk you through it.
                    </span>
                  </p>
                  <div className="flex flex-wrap items-center gap-2 pl-6">
                    {manual.map((s) => (
                      <Button key={s.id} size="sm" onClick={() => useApps.setState({ guide: refFor(app.requirements, s.id) })}>
                        <BookOpen className="size-3.5" /> How to install {s.label}
                      </Button>
                    ))}
                  </div>
                  <div className="pl-6">
                    <Checkbox checked={force} onChange={setForce} label={`Install without ${manual.map((s) => s.label).join(' and ')}`} />
                  </div>
                </div>
              )}
            </section>
          )}

          {!!app.notes?.length && (
            <section className="rounded-lg border border-border bg-panel-2/60 px-3 py-2.5">
              {app.notes.map((n) => (
                <p key={n} className="flex gap-2 py-0.5 text-[13px] text-muted">
                  <Info className="mt-0.5 size-3.5 shrink-0 text-faint" />
                  {n}
                </p>
              ))}
            </section>
          )}

          <Checkbox checked={opts.launchAfter} onChange={(v) => patch({ launchAfter: v })} label="Launch when finished" />
        </div>
      )}
    </Dialog>
  )
}
