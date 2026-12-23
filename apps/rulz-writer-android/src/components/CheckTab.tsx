import { Crosshair, EyeOff, ListChecks, Play, ScanSearch, Square } from 'lucide-react'
import { memo, useState } from 'react'
import { toast } from 'sonner'
import type { CheckFinding } from '@shared/novel'
import type { WritingJob } from '@shared/phone'
import { findingKey, locateQuote } from '@shared/novelChecks'
import { findScene } from '@shared/novelOutline'
import { countOutcomes, findingsKey, isActive, progressLine, runScope, type ChapterRun, type StoredCheck } from '../lib/chapterCheck'
import { isRunning } from '../lib/jobs'
import { startCheck } from '../stores/actions'
import { isChapterCheckJob, useChapterCheck } from '../stores/chapterCheck'
import { useScene } from '../stores/editor'
import { useJobs, useProjectJobs } from '../stores/jobs'
import { useLink } from '../stores/link'
import { useProject } from '../stores/project'
import { useUi } from '../stores/ui'
import { JobShell } from './JobCards'
import { Badge, Button, Spinner } from './ui'

/** One shared empty list: a selector that returns a new [] each time makes React re-render forever. */
const NO_KEYS: readonly string[] = Object.freeze([])

const TYPE_LABEL: Record<CheckFinding['type'], string> = {
  continuity: 'Continuity',
  character: 'Character',
  timeline: 'Timeline',
  pov: 'Point of view',
  tense: 'Tense',
  other: 'Other'
}

/** The consistency check of the scene being written: findings to tap, show in the text, or dismiss. */
export function CheckTab() {
  const state = useProject((s) => s.state)
  const sceneId = useUi((s) => s.sceneId)
  const run = useChapterCheck((s) => s.run)
  const stored = useChapterCheck((s) => s.findings)
  const computerId = useLink((s) => s.currentId)
  const jobs = useProjectJobs(state?.folder).filter((j) => j.request.action === 'checkScene' && !isChapterCheckJob(j.id))
  const [busy, setBusy] = useState(false)
  if (!state) return null
  const found = sceneId ? findScene(state.outline, sceneId) : null
  if (!found) return <p className="px-6 py-10 text-center text-[14px] text-faint">Choose a scene on the Write page first.</p>
  const scope = runScope(run, state.folder, computerId)
  const mine = scope === 'here' ? run : null
  const elsewhere = scope === 'elsewhere' && isActive(run) ? run : null
  // Only a chapter check going in this project holds the single-scene check back; any active run holds back a new one.
  const running = jobs.some(isRunning) || mine?.status === 'running'
  const chapterBusy = running || isActive(run)
  const sceneCount = found.chapter.scenes.length
  const chapterFindings = found.chapter.scenes.flatMap((s) => {
    const check = stored[findingsKey(computerId, state.folder)]?.[s.id]
    return check ? [{ scene: s, check }] : []
  })

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
        <p className="text-[13.5px] text-muted">Checks “{found.scene.title}” against your story bible and the earlier story, and lists what doesn’t fit.</p>
        <div className="flex flex-wrap gap-2">
          <Button
            variant="primary"
            disabled={running || busy}
            onClick={async () => {
              setBusy(true)
              try {
                await startCheck()
              } finally {
                setBusy(false)
              }
            }}
          >
            {running || busy ? <Spinner /> : <ScanSearch size={16} />} Check this scene
          </Button>
          <Button disabled={chapterBusy || busy || sceneCount === 0} onClick={() => void useChapterCheck.getState().start(found.chapter.id)}>
            <ListChecks size={16} /> Check this chapter
          </Button>
        </div>
        <p className="text-[12.5px] text-faint">
          The chapter check goes through “{found.chapter.title}” ({sceneCount} {sceneCount === 1 ? 'scene' : 'scenes'}) one by one, skipping scenes it has already checked.
        </p>
        {elsewhere && (
          <div className="flex items-center gap-2 rounded-xl border border-border bg-panel-2 p-2.5 text-[12.5px] text-muted">
            <span className="min-w-0 flex-1">
              A chapter check of “{elsewhere.chapterTitle}” is {elsewhere.status === 'paused' ? 'paused' : 'running'} in another project or on another computer.
            </span>
            <Button size="sm" onClick={() => void useChapterCheck.getState().stop()}>
              <Square size={13} /> Stop
            </Button>
          </div>
        )}
        {mine && <RunCard run={mine} />}
        {jobs.map((job) => (job.status === 'done' && job.result?.kind === 'check' ? <Findings key={job.id} job={job} /> : <JobShell key={job.id} job={job} />))}
        {chapterFindings.length > 0 && (
          <section className="space-y-3">
            <h2 className="text-[13px] font-medium text-muted">Chapter check: “{found.chapter.title}”</h2>
            {chapterFindings.map(({ scene, check }) => (
              <SceneFindings key={scene.id} sceneId={scene.id} title={scene.title} check={check} />
            ))}
          </section>
        )}
      </div>
    </div>
  )
}

/** Progress of the chapter check, or how it ended. */
function RunCard({ run }: { run: ChapterRun }) {
  const connected = useLink((s) => s.state.kind === 'connected')
  const outline = useProject((s) => s.state?.outline)
  const title = (id: string): string => (outline && findScene(outline, id)?.scene.title) || 'A scene'
  const c = countOutcomes(run)
  const notes = run.sceneIds.flatMap((id) => {
    const o = run.outcomes[id]
    if (o?.kind === 'skipped') return [`${title(id)} ${o.reason}.`]
    if (o?.kind === 'failed') return [`${title(id)} didn’t finish: ${o.message}`]
    return []
  })
  const active = isActive(run)
  const sceneTitle = run.sceneIds[run.index] ? title(run.sceneIds[run.index]) : ''

  return (
    <section className="space-y-3 rounded-2xl border border-border bg-panel p-3.5">
      <div className="flex items-center gap-2">
        {run.status === 'running' && <Spinner className="text-accent" />}
        <div className="min-w-0 flex-1 text-[14px] font-medium">
          {run.status === 'running' && `Chapter check · ${progressLine(run)}`}
          {run.status === 'paused' && `Chapter check paused · ${progressLine(run)}`}
          {run.status === 'finished' && 'Chapter check done'}
          {run.status === 'stopped' && 'Chapter check stopped'}
        </div>
        {run.status === 'running' && (
          <Button size="sm" onClick={() => void useChapterCheck.getState().stop()}>
            <Square size={13} /> Stop
          </Button>
        )}
      </div>
      {run.status === 'running' && (
        <p className="text-[13px] text-muted">{connected ? `Checking “${sceneTitle}”. You can leave this page.` : 'Waiting for the computer. The check goes on when it is back.'}</p>
      )}
      {run.status === 'paused' && (
        <>
          <p className="text-[13.5px] text-body">{run.reason}</p>
          <div className="flex flex-wrap gap-2">
            <Button size="sm" variant="outline" onClick={() => useChapterCheck.getState().resume()}>
              <Play size={14} /> Resume
            </Button>
            <Button size="sm" onClick={() => void useChapterCheck.getState().stop()}>
              <Square size={13} /> Stop
            </Button>
          </div>
        </>
      )}
      {!active && (
        <>
          <p className="text-[13.5px] text-body">
            {c.checked} checked, {c.findings} possible {c.findings === 1 ? 'problem' : 'problems'}
            {c.skipped ? `, ${c.skipped} skipped` : ''}
            {c.failed ? `, ${c.failed} didn’t finish` : ''}
            {c.left ? `, ${c.left} not reached` : ''}.
          </p>
        </>
      )}
      {notes.length > 0 && (
        <ul className="space-y-1 text-[12.5px] text-muted">
          {notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}
      {!active && (
        <div className="flex justify-end">
          <Button size="sm" onClick={() => useChapterCheck.getState().clearRun()}>
            Done
          </Button>
        </div>
      )}
    </section>
  )
}

/** One finding: what is wrong, with buttons to show it in the text and to dismiss it. */
function FindingCard({ f, hidden, onShow, onDismiss }: { f: CheckFinding; hidden: boolean; onShow: () => void; onDismiss: () => void }) {
  return (
    <li className="space-y-1.5 rounded-xl border border-border bg-panel-2 p-3 text-[14px]">
      <div className="flex items-center gap-2">
        <Badge tone="warn">{TYPE_LABEL[f.type] ?? f.type}</Badge>
        {hidden && <Badge>Dismissed</Badge>}
      </div>
      {f.quote && <blockquote className="border-l-2 border-accent pl-2.5 text-body italic">{f.quote}</blockquote>}
      <p>{f.problem}</p>
      {f.conflictsWith && <p className="text-[13px] text-muted">Conflicts with: {f.conflictsWith}</p>}
      {f.suggestion && <p className="text-[13px] text-muted">Suggestion: {f.suggestion}</p>}
      <div className="flex flex-wrap gap-2 pt-1">
        <Button size="sm" onClick={onShow}>
          <Crosshair size={15} /> Show in the text
        </Button>
        <Button size="sm" variant="ghost" onClick={onDismiss}>
          <EyeOff size={15} /> {hidden ? 'Bring back' : 'Dismiss'}
        </Button>
      </div>
    </li>
  )
}

/** Shows a passage of the open scene; says what to do when the finding belongs to another scene. */
function showInOpenScene(sceneId: string, f: CheckFinding): void {
  const open = useUi.getState().sceneId
  if (open !== sceneId) {
    useUi.getState().setScene(sceneId)
    return void toast.message('Opened that scene. Tap Show in the text again.')
  }
  const b = useScene.getState().buffer
  if (!b) return void toast.error('Open that scene first.')
  const at = locateQuote(b.text, f.quote)
  if (!at) return void toast.error('I can’t find that passage. The text may have changed since the check.')
  useScene.getState().select(at.from, at.to)
  useUi.getState().setTab('write')
}

/** The kept findings of one scene of the chapter check. (Memo: a running check redraws the tab several times a second.) */
const SceneFindings = memo(function SceneFindings({ sceneId, title, check }: { sceneId: string; title: string; check: StoredCheck }) {
  const dismissedKeys = useProject((s) => s.state?.dismissed[sceneId] ?? NO_KEYS)
  const dismissFinding = useProject((s) => s.dismissFinding)
  const [showHidden, setShowHidden] = useState(false)
  const all = check.findings.map((f) => ({ f, key: findingKey(f) }))
  const hidden = all.filter((x) => dismissedKeys.includes(x.key))
  const shown = showHidden ? all : all.filter((x) => !dismissedKeys.includes(x.key))

  return (
    <div className="space-y-2.5 rounded-2xl border border-border bg-panel p-3.5">
      <button className="flex w-full items-center justify-between gap-2 text-left" onClick={() => useUi.getState().setScene(sceneId)}>
        <span className="min-w-0 truncate text-[14px] font-medium">{title}</span>
        <span className="shrink-0 text-[12px] text-muted underline">Open scene</span>
      </button>
      <p className="text-[12px] text-faint">Checked {new Date(check.at).toLocaleString()}</p>
      {all.length === 0 && <p className="text-[14px] text-muted">Nothing found.</p>}
      {all.length > 0 && shown.length === 0 && <p className="text-[14px] text-muted">All {all.length} findings are dismissed.</p>}
      <ul className="space-y-2.5">
        {shown.map(({ f, key }) => {
          const isHidden = dismissedKeys.includes(key)
          return <FindingCard key={key} f={f} hidden={isHidden} onShow={() => showInOpenScene(sceneId, f)} onDismiss={() => void dismissFinding(sceneId, key, !isHidden)} />
        })}
      </ul>
      {hidden.length > 0 && (
        <button className="text-[13px] text-muted underline" onClick={() => setShowHidden(!showHidden)}>
          {showHidden ? 'Hide dismissed' : `Show ${hidden.length} dismissed`}
        </button>
      )}
    </div>
  )
})

const Findings = memo(function Findings({ job }: { job: WritingJob }) {
  const result = job.result?.kind === 'check' ? job.result : null
  const dismissedKeys = useProject((s) => (result ? (s.state?.dismissed[result.sceneId] ?? NO_KEYS) : NO_KEYS))
  const dismissFinding = useProject((s) => s.dismissFinding)
  const dismiss = useJobs((s) => s.dismiss)
  const [showHidden, setShowHidden] = useState(false)
  if (!result) return null

  const all = result.findings.map((f) => ({ f, key: findingKey(f) }))
  const hidden = all.filter((x) => dismissedKeys.includes(x.key))
  const shown = showHidden ? all : all.filter((x) => !dismissedKeys.includes(x.key))

  return (
    <JobShell job={job}>
      {all.length === 0 && <p className="text-[14px] text-muted">Nothing found. The scene fits what the story bible and earlier scenes say.</p>}
      {all.length > 0 && shown.length === 0 && <p className="text-[14px] text-muted">All {all.length} findings are dismissed.</p>}
      <ul className="space-y-2.5">
        {shown.map(({ f, key }) => {
          const isHidden = dismissedKeys.includes(key)
          return <FindingCard key={key} f={f} hidden={isHidden} onShow={() => showInOpenScene(result.sceneId, f)} onDismiss={() => void dismissFinding(result.sceneId, key, !isHidden)} />
        })}
      </ul>
      <div className="flex flex-wrap items-center justify-between gap-2">
        {hidden.length > 0 ? (
          <button className="text-[13px] text-muted underline" onClick={() => setShowHidden(!showHidden)}>
            {showHidden ? 'Hide dismissed' : `Show ${hidden.length} dismissed`}
          </button>
        ) : (
          <span />
        )}
        <Button size="sm" onClick={() => void dismiss(job.id)}>
          Done
        </Button>
      </div>
    </JobShell>
  )
})
