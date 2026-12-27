import { Github, LoaderCircle, Lock } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import type { GithubPlan, GithubProblem } from '@shared/types'
import { errorMessage, invoke } from '../lib/api'
import { formatBytes } from '../lib/format'
import { useWorkspace } from '../stores/workspace'
import { Badge, Button, Dialog, Input } from './ui'

type View = { kind: 'working'; text: string; saving?: boolean } | { kind: 'error'; text: string } | { kind: 'plan'; plan: GithubPlan }

/** A list of every entry (it scrolls when long), with how many there are. */
function Names({ title, names, children, action }: { title: string; names: string[]; children?: ReactNode; action?: { label: string; run: (name: string) => void } }) {
  if (!names.length) return null
  return (
    <div>
      <div className="text-[13px] text-text">
        {title} ({names.length.toLocaleString('en-US')})
      </div>
      {children}
      <ul className="mt-1 max-h-40 space-y-0.5 overflow-auto font-mono text-[12px] text-muted">
        {names.map((n) => (
          <li key={n} className="flex items-center gap-2">
            <span className="min-w-0 flex-1 truncate" title={n}>
              {n}
            </span>
            {action && (
              <Button size="sm" onClick={() => action.run(n)}>
                {action.label}
              </Button>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}

const where = (p: GithubProblem): string => (p.file ? `${p.file}${p.line ? `:${p.line}` : ''}` : `Commit message${p.line ? `, line ${p.line}` : ''}`)

/**
 * Save to GitHub (this computer only): checks the project, shows what would be sent and asks every time, then sends
 * exactly that to the project's private repository. The app does every step; the model is never involved.
 */
export function GithubDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const project = useWorkspace((s) => s.project)
  const [view, setView] = useState<View>({ kind: 'working', text: 'Checking your project…' })
  const [name, setName] = useState('')
  // What the owner left out (from github:status): shown with Put back, so the list can always be made smaller.
  const [leftOut, setLeftOut] = useState<string[]>([])
  // The name the owner chose for the first save, kept for "Check again".
  const chosen = useRef<string | undefined>(undefined)
  const path = project?.path
  const isOpen = useRef(open)
  isOpen.current = open
  /** Counts the checks, so the answer of an older one, or of one the box was closed on, is not shown. */
  const asked = useRef(0)
  /** The check under way: the main process refuses a second one until it has ended. */
  const checking = useRef<Promise<unknown>>(Promise.resolve())

  const prepare = useCallback(
    async (repoName?: string) => {
      if (!path) return
      const mine = ++asked.current
      setView({ kind: 'working', text: 'Checking your project…' })
      await checking.current
      if (mine !== asked.current) return
      try {
        const check = invoke('github:prepare', path, repoName)
        checking.current = check.catch(() => undefined)
        const plan = await check
        if (mine !== asked.current) return
        if (plan.status === 'name') setName(plan.proposed)
        setView({ kind: 'plan', plan })
      } catch (e) {
        if (mine !== asked.current) return
        setView({ kind: 'error', text: errorMessage(e) })
      }
      await invoke('github:status', path).then(
        (st) => mine === asked.current && setLeftOut(st.leftOut),
        () => undefined
      )
    },
    [path]
  )

  useEffect(() => {
    if (!open) return
    chosen.current = undefined
    void prepare()
    return () => {
      asked.current++
    }
  }, [open, prepare])

  const leaveOut = async (file: string, leave = true): Promise<void> => {
    if (!path) return
    try {
      await invoke('github:leaveOut', path, file, leave)
      if (isOpen.current) await prepare(chosen.current)
    } catch (e) {
      if (isOpen.current) setView({ kind: 'error', text: errorMessage(e) })
    }
  }

  const send = async (planId: string): Promise<void> => {
    if (!path) return
    setView({ kind: 'working', text: 'Saving to GitHub… This window stays open until it is done.', saving: true })
    try {
      await invoke('github:save', path, planId)
      // The conversation has the notice with the link.
      onOpenChange(false)
    } catch (e) {
      setView({ kind: 'error', text: errorMessage(e) })
    }
  }

  const working = view.kind === 'working'
  const saving = working && !!view.saving
  const plan = view.kind === 'plan' ? view.plan : null
  const footer = (
    <>
      <Button onClick={() => onOpenChange(false)} disabled={saving}>
        {plan?.status === 'nothing' ? 'Close' : 'Cancel'}
      </Button>
      {plan?.status === 'name' && (
        <Button
          variant="primary"
          disabled={!name.trim()}
          onClick={() => {
            chosen.current = name.trim()
            void prepare(chosen.current)
          }}
        >
          Continue
        </Button>
      )}
      {(plan?.status === 'blocked' || view.kind === 'error') && <Button onClick={() => void prepare(chosen.current)}>Check again</Button>}
      {plan?.status === 'ready' && (
        <Button variant="primary" onClick={() => void send(plan.planId)}>
          <Github size={14} /> Save to GitHub
        </Button>
      )}
    </>
  )

  return (
    <Dialog
      open={open}
      onOpenChange={(o) => {
        // Not closed while a save is being sent: the result comes back here.
        if (!saving || o) onOpenChange(o)
      }}
      title="Save to GitHub"
      description="A private backup of this project in your GitHub account"
      className="w-[min(640px,calc(100vw-32px))]"
      footer={footer}
    >
      <div className="space-y-3 px-5 py-4 text-sm text-muted">
        {view.kind === 'working' && (
          <p className="flex items-center gap-2">
            <LoaderCircle size={15} className="animate-spin text-accent" /> {view.text}
          </p>
        )}
        {view.kind === 'error' && <p className="text-danger">{view.text}</p>}

        {plan?.status === 'name' && (
          <>
            <p>The first save makes a new private repository under your GitHub account. Choose its name:</p>
            <div className="flex items-center gap-2">
              <span className="shrink-0 font-mono text-[13px] text-text">{plan.login} /</span>
              <Input value={name} onChange={(e) => setName(e.target.value)} maxLength={100} aria-label="Repository name" autoFocus />
              <Badge tone="ok">
                <Lock size={11} /> Private
              </Badge>
            </div>
            {plan.why && <p className="text-warn">{plan.why}</p>}
          </>
        )}

        {plan?.status === 'blocked' && (
          <>
            <p className="text-warn">{plan.why}</p>
            <ul className="space-y-1.5">
              {plan.problems.map((p, i) => (
                <li key={`${p.file}:${p.line ?? ''}:${i}`} className="flex items-center gap-2 rounded-md border border-border bg-panel-2 px-2.5 py-1.5">
                  <div className="min-w-0 flex-1">
                    <div className="truncate font-mono text-[12px] text-text" title={where(p)}>
                      {where(p)}
                    </div>
                    <div className="text-[12px]">
                      {p.what}
                      {p.masked && <span className="ml-1.5 font-mono">{p.masked}</span>}
                    </div>
                  </div>
                  {p.file && (
                    <Button size="sm" onClick={() => void leaveOut(p.file)}>
                      Leave this file out
                    </Button>
                  )}
                </li>
              ))}
            </ul>
            <p className="text-[12px]">The check looks for common kinds of keys and passwords. It can't find every secret, so look over what you save.</p>
          </>
        )}

        {plan?.status === 'nothing' && (
          <p>
            Nothing changed since the last save to{' '}
            <a href={plan.repo.url} target="_blank" rel="noreferrer" className="text-link">
              {plan.repo.fullName}
            </a>
            .
          </p>
        )}

        {plan?.status === 'ready' && (
          <>
            <div className="flex items-center gap-2">
              <Github size={15} className="text-text" />
              <span className="font-mono text-[13px] text-text">{plan.repo.fullName}</span>
              <Badge tone="ok">
                <Lock size={11} /> Private
              </Badge>
              {plan.repo.isNew && <Badge>New</Badge>}
            </div>
            <p>
              <b className="text-text">{plan.files.toLocaleString('en-US')}</b> file{plan.files === 1 ? '' : 's'}, {formatBytes(plan.bytes)}. Your .gitignore is followed, and these are not
              sent:
            </p>
            <Names title="Always left out (keys, settings with passwords, installed packages, workflows)" names={plan.leftOut.fixed} />
            <Names title="These folders are separate git projects and are not saved" names={plan.leftOut.nested} />
            <Names title="Pictures, fonts, archives and other binary files sent (the text inside them was checked)" names={plan.leftOut.binaries} />
            <div>
              <div className="text-[13px] text-text">Description of this save</div>
              <pre className="mt-1 max-h-32 overflow-auto rounded-md border border-border bg-panel-2 px-2.5 py-1.5 text-[12px] whitespace-pre-wrap">{plan.message}</pre>
              {plan.omittedTitles > 0 && (
                <p className="mt-1 text-[12px] text-warn">
                  {plan.omittedTitles} task title{plan.omittedTitles === 1 ? '' : 's'} left out of the description: they look like they hold a password or key.
                </p>
              )}
            </div>
            <p className="text-[12px]">
              {plan.checked.toLocaleString('en-US')} file{plan.checked === 1 ? '' : 's'} checked for passwords and keys. The check can't find every secret (a short,
              plain password looks like any other word), so look over what you save.
            </p>
          </>
        )}

        {!working && plan?.status !== 'name' && (
          <Names title="Left out by you" names={leftOut} action={{ label: 'Put back', run: (n) => void leaveOut(n, false) }} />
        )}
      </div>
    </Dialog>
  )
}
