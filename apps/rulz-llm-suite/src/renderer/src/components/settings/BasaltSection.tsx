import * as Collapsible from '@radix-ui/react-collapsible'
import { ArrowDownToLine, ChevronRight, CircleAlert, CircleCheck, Download, FolderSearch, LoaderCircle, RefreshCw, Trash2, Wrench, X } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import { BASALT_REPO, GITHUB_REPO, isBlackwellName, type BasaltCheck, type BasaltStatus } from '@shared/basalt'
import type { BasaltSettings } from '@shared/types'
import { invoke } from '../../lib/api'
import { formatBytes } from '../../lib/format'
import { useApp } from '../../stores/app'
import { useBasalt } from '../../stores/basalt'
import { useModels } from '../../stores/models'
import { Button, Field, IconButton, ProgressBar } from '../ui'
import { ConfirmDialog } from '../writing/common'
import { PathInput } from './PathInput'

/**
 * "owner/name" in what was typed or pasted: that, or the address of the repository. '' gives Basalt's own repository;
 * null = neither.
 */
export function repoOf(text: string): string | null {
  const s = text.trim().replace(/^https?:\/\/(www\.)?github\.com\//i, '').replace(/[?#].*$/, '')
  const repo = s.split('/').slice(0, 2).join('/').replace(/\.git$/i, '')
  if (!text.trim()) return BASALT_REPO
  return GITHUB_REPO.test(repo) ? repo : null
}

/** Why Basalt cannot run on this PC's cards, going by their names; null when one can, or when they are not known yet. */
export function cardProblem(names: string[] | null): string | null {
  if (!names || names.some(isBlackwellName)) return null
  return names.length ? `This PC has no such card (${names.join(', ')}), so Basalt cannot run here.` : 'No NVIDIA card was found in this PC, so Basalt cannot run here.'
}

/** A check that failed because something is missing that Set up brings. */
const solvedBySetUp = (c: BasaltCheck): boolean => c.status === 'fail' && (c.id === 'python' || c.id === 'cublas')

/** Whether Set up can help. */
export const canSetUp = (s: Pick<BasaltStatus, 'folder' | 'checks'>): boolean => !!s.folder && s.checks.some(solvedBySetUp)

/** Checks about what the app chooses itself at a load (port, model), or does not offer (video). */
const NOT_SHOWN = ['port', 'web_port', 'model', 'config', 'arguments', 'video']

/** The checks worth reading in Basalt's own words: what failed besides the problem already shown, and its warnings. */
export function remarks(s: Pick<BasaltStatus, 'checks' | 'ready' | 'problem'>): BasaltCheck[] {
  // Basalt says how to do by hand what Set up does. Below the app's own sentence about Set up (problemOf in
  // main/basalt/doctor.ts) that would be a second instruction; below another problem it is what explains the button.
  const setUpAsked = !!s.problem?.includes('Press Set up')
  return s.checks.filter(
    (c) => (c.status === 'warn' || (c.status === 'fail' && !s.ready)) && c.message && !NOT_SHOWN.includes(c.id) && !(setUpAsked && solvedBySetUp(c)) && !s.problem?.toLowerCase().includes(c.message.toLowerCase())
  )
}

/** Basalt, the second engine (Settings, Basalt): installing it, whether it can run, updates, and a folder of your own. */
export function BasaltSection() {
  const status = useBasalt((s) => s.status)
  const looking = useBasalt((s) => s.looking)
  const { load } = useBasalt.getState()
  useEffect(() => void load(), [load])

  return (
    <>
      {!status ? (
        <div className="flex items-center justify-between gap-3 text-xs text-muted">
          {looking ? 'Looking for Basalt…' : 'Whether Basalt is installed is not known yet.'}
          <CheckAgain />
        </div>
      ) : (
        <>
          {status.source === null && !status.busy && <NotInstalled status={status} />}
          {status.source !== null && <InUse status={status} />}
          {status.busy && <Running busy={status.busy} />}
          {status.outcome && !status.busy && (
            <div className={`flex items-start gap-2 rounded-lg border p-3 text-xs ${status.outcome.ok ? 'border-ok/30 bg-ok/5' : 'border-danger/40 bg-danger/5'}`}>
              {status.outcome.ok ? <CircleCheck size={14} className="shrink-0 text-ok" /> : <CircleAlert size={14} className="shrink-0 text-danger-text" />}
              <span className="min-w-0 break-words">{status.outcome.message}</span>
            </div>
          )}
          <Log />
        </>
      )}
      <Places />
    </>
  )
}

function CheckAgain() {
  const looking = useBasalt((s) => s.looking)
  const { refresh } = useBasalt.getState()
  return (
    <Button size="sm" onClick={() => void refresh()} disabled={looking}>
      <RefreshCw size={14} className={looking ? 'animate-spin' : undefined} /> Check again
    </Button>
  )
}

/** Deletes what the app has of Basalt, after a question. */
function RemoveButton({ title, body, disabled }: { title: string; body: string; disabled: boolean }) {
  const removing = useBasalt((s) => s.removing)
  const [ask, setAsk] = useState(false)
  const { remove } = useBasalt.getState()
  return (
    <>
      <Button size="sm" variant="ghost" onClick={() => setAsk(true)} disabled={disabled}>
        {removing ? <LoaderCircle size={14} className="animate-spin" /> : <Trash2 size={14} />} Remove
      </Button>
      <ConfirmDialog open={ask} onOpenChange={setAsk} title={title} confirm="Remove" onConfirm={() => void remove()} body={<p>{body}</p>} />
    </>
  )
}

/** What Basalt is and needs, and the button that installs it. */
function NotInstalled({ status }: { status: BasaltStatus }) {
  const hardware = useModels((s) => s.hardware)
  const removing = useBasalt((s) => s.removing)
  const [ask, setAsk] = useState(false)
  const { install } = useBasalt.getState()
  const problem = cardProblem(hardware ? hardware.gpus.map((g) => g.name) : null)
  // It was installed, but files of it are gone.
  const damaged = status.checks.some((c) => c.id === 'install') ? status.problem : null
  return (
    <div className="space-y-3">
      <p className="text-[13px] text-body">Basalt is made for RTX 50-series cards and runs its own model files (.basalt), which you find on the Discover page.</p>
      <p className="text-xs text-muted">
        It needs an RTX 50-series card and NVIDIA driver 580 or newer. Installing downloads about 0.6 GB: Basalt, Python and an NVIDIA library. Everything stays in the app's own folder and takes about 1 GB there.
      </p>
      {damaged && <Warning>{damaged}</Warning>}
      {problem && <Warning>{problem}</Warning>}
      {status.leftovers && <p className="text-xs text-muted">Files that the app downloaded for Basalt earlier are still there. Installing uses them again.</p>}
      <div className="flex flex-wrap items-center gap-2">
        <Button size={problem ? 'sm' : undefined} variant={problem ? 'ghost' : 'primary'} onClick={() => (problem ? setAsk(true) : void install())} disabled={removing}>
          <Download size={14} /> {problem ? 'Install anyway' : 'Install'}
        </Button>
        {status.leftovers && (
          <RemoveButton
            title="Remove what is left of Basalt?"
            body="What the app downloaded for Basalt is deleted. Your .basalt models stay. A Basalt folder of your own that was set up here has to be set up again."
            disabled={removing}
          />
        )}
      </div>
      <ConfirmDialog
        open={ask}
        onOpenChange={setAsk}
        title="Install Basalt anyway?"
        danger={false}
        confirm="Install"
        onConfirm={() => void install()}
        body={
          <>
            <p>{problem}</p>
            <p>You can still install it, for example before you put another card in. It downloads about 0.6 GB.</p>
          </>
        }
      />
    </div>
  )
}

/** The Basalt in use: its version and card or what is wrong with it, and what can be done. */
function InUse({ status }: { status: BasaltStatus }) {
  const checking = useBasalt((s) => s.checking)
  const looking = useBasalt((s) => s.looking)
  const removing = useBasalt((s) => s.removing)
  const { check, install, prepare } = useBasalt.getState()
  const { ready, latest } = status
  const own = status.source === 'own'
  const blocked = !!status.busy || removing
  const card = status.gpus.find((g) => g.main)
  const notFound = status.checks.some((c) => c.id === 'install')
  return (
    <div className="space-y-3">
      <div className={`rounded-lg border p-3 text-xs ${ready ? 'border-ok/30 bg-ok/5' : 'border-warn/40 bg-warn/10'}`}>
        <div className="flex items-center gap-2 font-medium">
          {ready ? <CircleCheck size={14} className="shrink-0 text-ok" /> : <CircleAlert size={14} className="shrink-0 text-warn" />}
          {notFound ? 'Basalt was not found' : `Basalt${status.version ? ` ${status.version}` : ''} is ${ready ? 'ready' : 'not ready'}`}
        </div>
        {status.problem && <div className="mt-1 break-words text-warn-text">{status.problem}</div>}
        {card && (
          <div className="mt-1 text-muted">
            Card: GPU{card.index}, {card.name}
          </div>
        )}
        {status.folder && !notFound && <div className="mt-1 font-mono text-[11px] break-all text-muted">{status.folder}</div>}
        {remarks(status).map((c, i) => (
          <div key={i} className="mt-1 break-words text-muted">
            Basalt says: {c.message}
          </div>
        ))}
      </div>
      {latest && !own && (
        <p className="text-xs text-muted">
          {status.updateAvailable ? `${latest.version === status.version ? 'Another build of ' : ''}Basalt ${latest.version} is out (${formatBytes(latest.sizeBytes, 0)}).${latest.minDriver ? ` It needs NVIDIA driver ${latest.minDriver} or newer.` : ''}` : 'This is the newest release.'}
        </p>
      )}
      <div className="flex flex-wrap gap-2">
        {canSetUp(status) && (
          <Button size="sm" variant="primary" onClick={() => void prepare()} disabled={blocked || looking}>
            <Wrench size={14} /> Set up
          </Button>
        )}
        {status.updateAvailable && latest && (
          <Button size="sm" variant="primary" onClick={() => void install()} disabled={blocked}>
            <ArrowDownToLine size={14} /> Update to {latest.version}
          </Button>
        )}
        {(own || !ready) && <CheckAgain />}
        {!own && (
          <>
            <Button size="sm" onClick={() => void check()} disabled={checking || blocked}>
              <RefreshCw size={14} className={checking ? 'animate-spin' : undefined} /> Check for updates
            </Button>
            <RemoveButton
              title="Remove Basalt?"
              body="Basalt and what the app downloaded for it are deleted. Your .basalt models stay, but cannot be loaded until you install it again."
              disabled={blocked}
            />
          </>
        )}
      </div>
    </div>
  )
}

/** The running install or set-up: its step and a bar while something is downloaded. */
function Running({ busy }: { busy: NonNullable<BasaltStatus['busy']> }) {
  const { cancel } = useBasalt.getState()
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="flex min-w-0 items-center gap-2">
          <LoaderCircle size={12} className="shrink-0 animate-spin text-muted" />
          <span role="status">{busy.step}</span>
          {busy.total ? <span className="text-muted">{`${formatBytes(busy.done, 0)} of ${formatBytes(busy.total, 0)}`}</span> : null}
        </span>
        <IconButton size="sm" label="Stop" onClick={() => void cancel()}>
          <X size={13} />
        </IconButton>
      </div>
      {busy.total ? <ProgressBar value={busy.done / busy.total} /> : null}
    </div>
  )
}

/** What the last install or set-up did, line by line, behind a disclosure. */
function Log() {
  const log = useBasalt((s) => s.log)
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLPreElement>(null)
  useEffect(() => {
    if (box.current) box.current.scrollTop = box.current.scrollHeight
  }, [log, open])
  if (!log.length) return null
  return (
    <Disclosure label="Log" open={open} setOpen={setOpen}>
      <pre ref={box} className="max-h-64 overflow-y-auto rounded-lg border border-border bg-panel-2 p-2 font-mono text-[11px] whitespace-pre-wrap text-muted">
        {log.join('\n')}
      </pre>
    </Disclosure>
  )
}

/** A folder of your own, and where releases come from. */
function Places() {
  const basalt = useApp((s) => s.settings?.basalt)
  const update = useApp((s) => s.updateSettings)
  const busy = useBasalt((s) => !!s.status?.busy)
  const [open, setOpen] = useState(false)
  if (!basalt) return null
  const save = (patch: Partial<BasaltSettings>): void => void update({ basalt: { ...basalt, ...patch } })
  const setRepo = (text: string): boolean => {
    const repo = repoOf(text)
    if (repo) save({ repo })
    else toast.error(`"${text}" is not a GitHub repository. Write it as owner/name.`)
    return !!repo
  }
  return (
    <>
      <Field label="Basalt folder" hint="Only for a Basalt you built or unpacked yourself. The app never updates or deletes it. Empty = the one the app installs.">
        <div className="flex gap-2">
          <PathInput value={basalt.folder} placeholder="Installed by the app" onCommit={(folder) => save({ folder })} />
          <Button
            disabled={busy}
            onClick={async () => {
              const folder = await invoke('dialog:pickFolder', { title: 'Your Basalt folder (with bin, serve and data in it)', defaultPath: basalt.folder || undefined })
              if (folder) save({ folder })
            }}
          >
            <FolderSearch size={14} /> Browse
          </Button>
        </div>
      </Field>
      <Disclosure label="Advanced" open={open} setOpen={setOpen}>
        <Field label="Releases from" hint={`A GitHub repository, for a changed Basalt of someone else. The app checks the signature of ${BASALT_REPO} only, so choose one you trust. Empty = ${BASALT_REPO}.`}>
          <PathInput value={basalt.repo} placeholder={BASALT_REPO} onCommit={setRepo} />
        </Field>
      </Disclosure>
    </>
  )
}

function Disclosure({ label, open, setOpen, children }: { label: string; open: boolean; setOpen: (open: boolean) => void; children: ReactNode }) {
  return (
    <Collapsible.Root open={open} onOpenChange={setOpen}>
      <Collapsible.Trigger className="flex items-center gap-1 rounded text-xs font-medium text-muted hover:text-text focus-visible:ring-2 focus-visible:ring-accent/50 focus-visible:outline-none">
        <ChevronRight size={14} className={open ? 'rotate-90 transition-transform' : 'transition-transform'} />
        {label}
      </Collapsible.Trigger>
      <Collapsible.Content className="mt-3">{children}</Collapsible.Content>
    </Collapsible.Root>
  )
}

function Warning({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn-text">
      <CircleAlert size={14} className="mt-px shrink-0 text-warn" />
      <div className="min-w-0 break-words">{children}</div>
    </div>
  )
}
