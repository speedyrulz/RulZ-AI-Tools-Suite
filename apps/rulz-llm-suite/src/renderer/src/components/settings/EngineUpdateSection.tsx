import { ArrowDownToLine, CircleAlert, CircleCheck, RefreshCw, Trash2, Undo2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { EngineBuildRecord, EngineCleanupItem } from '@shared/engineUpdate'
import { formatBytes } from '../../lib/format'
import { useEngineUpdate } from '../../stores/engineUpdate'
import { Button, Dialog } from '../ui'
import { ConfirmDialog } from '../writing/common'

const sameDir = (a: string | null | undefined, b: string | null | undefined): boolean => !!a && !!b && a.replace(/[\\/]+$/, '').toLowerCase() === b.replace(/[\\/]+$/, '').toLowerCase()

/** The folder a cmake argument list builds into (the value after -B). */
const buildDirOf = (args: string[] | null): string => (args ? (args[args.indexOf('-B') + 1] ?? '') : '')

/** One cmake argument as it would read on a command line. */
const quoted = (a: string): string => (/[\s;"]/.test(a) ? `"${a}"` : a)

/**
 * The llama.cpp updater (Settings, Engine): the installed build, the checkout and the newest release; Update builds the
 * newest release into a new folder and tests it; Switch now, Switch back and Clean up old builds.
 */
export function EngineUpdateSection() {
  const status = useEngineUpdate((s) => s.status)
  const log = useEngineUpdate((s) => s.log)
  const checking = useEngineUpdate((s) => s.checking)
  const unloadPrompt = useEngineUpdate((s) => s.unloadPrompt)
  const sizing = useEngineUpdate((s) => s.sizing)
  const { init, check, start, cancel, switchTo, dismissUnload, cleanupList, cleanup } = useEngineUpdate.getState()
  const [askUpstream, setAskUpstream] = useState(false)
  const [confirm, setConfirm] = useState<{ addUpstream: boolean } | null>(null)
  const [cleanItems, setCleanItems] = useState<EngineCleanupItem[] | null>(null)
  const [cleanPicked, setCleanPicked] = useState<string[]>([])
  const [confirmClean, setConfirmClean] = useState(false)
  const logRef = useRef<HTMLPreElement>(null)

  useEffect(() => {
    void init()
  }, [init])

  useEffect(() => {
    const el = logRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [log])

  if (!status) return null
  const c = status.check
  const busy = status.running || status.switching || status.cleaning
  const newest = c?.newest
  const canUpdate = !!c && !c.problem && !!newest && c.updateAvailable && !busy && !checking
  const ready = status.builds.filter((b) => b.state === 'ready' && !sameDir(b.exeDir, status.currentExeDir))
  const canSwitchBack = !!status.previousEngineDir && !sameDir(status.previousEngineDir, status.currentExeDir) && !busy

  const onUpdate = (): void => {
    if (!c) return
    if (!c.upstreamRemote) setAskUpstream(true)
    else setConfirm({ addUpstream: false })
  }

  const openCleanup = async (): Promise<void> => {
    const items = await cleanupList()
    if (!items) return
    setCleanItems(items)
    setCleanPicked(items.map((i) => i.dir))
  }

  return (
    <div className="space-y-3 border-t border-border pt-4">
      <div className="flex items-center justify-between gap-3">
        <div className="text-[13px] font-medium">llama.cpp updates</div>
        <div className="flex gap-2">
          <Button size="sm" onClick={() => void check()} disabled={checking || busy}>
            <RefreshCw size={14} className={checking ? 'animate-spin' : undefined} /> Check
          </Button>
          <Button size="sm" variant="primary" onClick={onUpdate} disabled={!canUpdate}>
            <ArrowDownToLine size={14} /> Update
          </Button>
        </div>
      </div>

      {c ? (
        <div className="grid grid-cols-[140px_1fr] gap-y-1 text-xs">
          <div className="text-muted">Installed build</div>
          <div>
            {c.installed.build !== null ? `b${c.installed.build}` : 'unknown'}
            {c.installed.commit && <span className="text-muted"> ({c.installed.commit})</span>}
          </div>
          <div className="text-muted">Checkout</div>
          <div>{c.checkout ? `at ${c.checkout.head}${c.checkout.branch ? ` on ${c.checkout.branch}` : ''}` : 'not found'}</div>
          {c.generator && (
            <>
              <div className="text-muted">Generator</div>
              <div>{c.generator}</div>
            </>
          )}
          {c.newFolder && (
            <>
              <div className="text-muted">New build folder</div>
              <div className="font-mono text-[11px] break-all">{c.newFolder}</div>
            </>
          )}
          <div className="text-muted">Newest release</div>
          <div>{newest ? newest.tag : <span className="text-warn">{c.newestError ?? 'unknown'}</span>}</div>
        </div>
      ) : (
        <p className="text-xs text-muted">Check looks up the newest llama.cpp build release and your llama.cpp folder.</p>
      )}

      {c?.problem && (
        <div className="rounded-lg border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn-text">{c.problem}</div>
      )}
      {c && !c.problem && newest && !c.updateAvailable && <div className="text-xs text-ok">The build in use is the newest release.</div>}

      {(status.running || log.length > 0) && (
        <div className="space-y-2">
          {status.running && (
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="flex items-center gap-2">
                <RefreshCw size={12} className="animate-spin text-muted" /> {status.step}
              </span>
              {status.cancelable && (
                <Button size="sm" variant="danger" onClick={() => void cancel()}>
                  Cancel
                </Button>
              )}
            </div>
          )}
          <pre ref={logRef} className="max-h-64 overflow-y-auto rounded-lg border border-border bg-panel-2 p-2 font-mono text-[11px] whitespace-pre-wrap text-muted">
            {log.join('\n')}
          </pre>
        </div>
      )}

      {status.outcome && !status.running && (
        <div className={`rounded-lg border p-3 text-xs ${status.outcome.ok ? 'border-ok/30 bg-ok/5' : 'border-danger/40 bg-danger/5'}`}>
          <div className="flex items-start gap-2">
            {status.outcome.ok ? <CircleCheck size={14} className="shrink-0 text-ok" /> : <CircleAlert size={14} className="shrink-0 text-danger" />}
            <span>{status.outcome.message}</span>
          </div>
          {status.outcome.warnings.map((w) => (
            <div key={w} className="mt-1 text-warn">
              {w}
            </div>
          ))}
        </div>
      )}

      {ready.map((b) => (
        <ReadyBuild key={b.dir} build={b} disabled={busy} onSwitch={() => void switchTo({ kind: 'build', dir: b.dir })} />
      ))}

      <div className="flex flex-wrap gap-2">
        {status.previousEngineDir && (
          <Button size="sm" onClick={() => void switchTo({ kind: 'previous' })} disabled={!canSwitchBack}>
            <Undo2 size={14} /> Switch back
          </Button>
        )}
        {status.builds.length > 0 && (
          <Button size="sm" variant="ghost" onClick={() => void openCleanup()} disabled={busy || sizing}>
            <Trash2 size={14} /> Clean up old builds
          </Button>
        )}
      </div>
      {status.previousEngineDir && <div className="font-mono text-[11px] break-all text-muted">Previous build: {status.previousEngineDir}</div>}

      <ConfirmDialog
        open={askUpstream}
        onOpenChange={setAskUpstream}
        title="Add the upstream remote?"
        danger={false}
        confirm="Add and continue"
        onConfirm={() => setConfirm({ addUpstream: true })}
        body={
          <>
            <p>Your llama.cpp folder has no remote for the official llama.cpp project. The update needs one to fetch the release.</p>
            <pre className="rounded-md border border-border bg-panel-2 p-2 font-mono text-[11px] whitespace-pre-wrap">git remote add upstream https://github.com/ggml-org/llama.cpp.git</pre>
            <p className="text-xs text-muted">Your own remotes stay as they are.</p>
          </>
        }
      />

      <Dialog
        open={!!confirm}
        onOpenChange={(o) => !o && setConfirm(null)}
        title={newest ? `Update llama.cpp to ${newest.tag}?` : 'Update llama.cpp?'}
        footer={
          <>
            <Button autoFocus variant="ghost" onClick={() => setConfirm(null)}>
              Cancel
            </Button>
            <Button
              variant="primary"
              onClick={() => {
                const addUpstream = confirm?.addUpstream ?? false
                setConfirm(null)
                if (newest) void start(newest.build, addUpstream)
              }}
            >
              Update
            </Button>
          </>
        }
      >
        <div className="space-y-2.5 px-5 py-4 text-[13px] text-body">
          <p>
            Your llama.cpp folder is fast-forwarded to {newest?.tag} and llama-server is built into a new folder. This takes about 10 to 30 minutes. The
            build in use stays as it is until you switch.
          </p>
          <p className="font-mono text-[11px] break-all text-muted">{c?.newFolder ?? buildDirOf(c?.cmakeArgs ?? null)}</p>
          {c?.generator && <p className="text-xs text-muted">Generator: {c.generator}</p>}
          <div className="text-xs text-muted">cmake arguments (copied from the build in use):</div>
          <pre className="max-h-48 overflow-y-auto rounded-md border border-border bg-panel-2 p-2 font-mono text-[11px] whitespace-pre-wrap">
            {(c?.cmakeArgs ?? []).map(quoted).join(' ')}
          </pre>
          <p className="text-xs text-muted">Once you switch to it, rentals will install {newest?.tag}.</p>
        </div>
      </Dialog>

      <Dialog
        open={!!unloadPrompt}
        onOpenChange={(o) => !o && dismissUnload()}
        title="Unload all and switch?"
        footer={
          <>
            <Button autoFocus variant="ghost" onClick={dismissUnload}>
              Cancel
            </Button>
            <Button variant="primary" onClick={() => unloadPrompt && void switchTo(unloadPrompt.target, true)}>
              Unload all and switch
            </Button>
          </>
        }
      >
        <div className="space-y-2 px-5 py-4 text-[13px] text-body">
          <p>These models are loaded or loading on this PC. The engine can only be switched when none are:</p>
          <ul className="list-disc pl-5 text-xs">
            {unloadPrompt?.names.map((n) => <li key={n}>{n}</li>)}
          </ul>
          <p className="text-xs text-muted">Models on rentals stay loaded.</p>
        </div>
      </Dialog>

      <Dialog
        open={!!cleanItems}
        onOpenChange={(o) => !o && setCleanItems(null)}
        title="Clean up old builds"
        footer={
          <>
            <Button autoFocus variant="ghost" onClick={() => setCleanItems(null)}>
              Close
            </Button>
            <Button variant="danger" disabled={!cleanPicked.length || sizing} onClick={() => setConfirmClean(true)}>
              <Trash2 size={14} /> Move to Recycle Bin
            </Button>
          </>
        }
      >
        <div className="space-y-2 px-5 py-4 text-[13px] text-body">
          {cleanItems && cleanItems.length === 0 ? (
            <p>There is nothing to clean up. The build in use, the previous build and your original build are always kept.</p>
          ) : (
            <>
              <p className="text-xs text-muted">The build in use, the previous build and your original build are always kept.</p>
              <ul className="divide-y divide-border rounded-md border border-border bg-panel-2">
                {cleanItems?.map((i) => (
                  <li key={i.dir} className="flex items-center gap-2 px-3 py-2">
                    <input
                      type="checkbox"
                      checked={cleanPicked.includes(i.dir)}
                      onChange={(e) => setCleanPicked((p) => (e.target.checked ? [...p, i.dir] : p.filter((d) => d !== i.dir)))}
                    />
                    <span className="min-w-0 flex-1 truncate font-mono text-[11px]">{i.dir}</span>
                    <span className="text-xs text-muted">
                      b{i.build} · {i.state}
                      {i.exists ? ` · ${formatBytes(i.bytes)}` : ' · folder gone'}
                    </span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      </Dialog>

      <ConfirmDialog
        open={confirmClean}
        onOpenChange={setConfirmClean}
        title={`Move ${cleanPicked.length} build folder${cleanPicked.length === 1 ? '' : 's'} to the Recycle Bin?`}
        confirm="Move to Recycle Bin"
        onConfirm={() => {
          const dirs = cleanPicked
          setCleanItems(null)
          void cleanup(dirs)
        }}
        body={<p>You can restore them from the Recycle Bin until it is emptied.</p>}
      />
    </div>
  )
}

function ReadyBuild({ build, disabled, onSwitch }: { build: EngineBuildRecord; disabled: boolean; onSwitch: () => void }) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-lg border border-ok/30 bg-ok/5 px-3 py-2 text-xs">
      <div className="min-w-0">
        <div className="font-medium">Build b{build.build} is ready</div>
        <div className="truncate font-mono text-[11px] text-muted">{build.exeDir}</div>
        {build.note && <div className="mt-0.5 text-warn">{build.note}</div>}
      </div>
      <Button size="sm" variant="primary" onClick={onSwitch} disabled={disabled}>
        Switch now
      </Button>
    </div>
  )
}
