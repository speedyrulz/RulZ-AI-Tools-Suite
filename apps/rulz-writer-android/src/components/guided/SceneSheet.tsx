import { Check, Copy, Square, X } from 'lucide-react'
import { useMemo, type ReactNode } from 'react'
import { toast } from 'sonner'
import { findScene } from '@shared/novelOutline'
import { GUIDED_PHONE_UPDATE_MESSAGE, guidedSkipQuestions } from '@shared/guided'
import {
  GUIDED_SCENE_BAD_ID_MESSAGE,
  GUIDED_SCENE_HAS_TEXT_MESSAGE,
  sceneActions,
  type GuidedSceneAction,
  type GuidedSceneJob,
  type GuidedSceneView
} from '@shared/guidedScene'
import {
  FLOW_STEPS,
  draftKey,
  draftPrefix,
  flowIndex,
  isSceneJobLive,
  jobOfScene,
  sceneJobTitle,
  sceneUsable,
  sceneWhere,
  type DraftField
} from '../../lib/guidedScene'
import { cn, counted } from '../../lib/format'
import { phoneWords } from '../../lib/phoneWords'
import { useGuided } from '../../stores/guided'
import { useGuidedScene } from '../../stores/guidedScene'
import { useProject } from '../../stores/project'
import { useUi } from '../../stores/ui'
import { Badge, Button, IconButton, Sheet, Spinner, Textarea } from '../ui'
import { ChangeSheet } from './ChangeSheet'
import { ContinuitySection, EarlierSheet } from './ContinuitySection'
import { DraftSection } from './DraftSection'
import { PlanSection } from './PlanSection'
import { QaSection } from './QaSection'
import { ReviewSection } from './ReviewSection'
import { SettingsSheet } from './SettingsSheet'
import { VersionsSheet } from './VersionsSheet'

// The scene loop on the phone (guided writing S3, design 11.7): one full sheet over the Guided tab with a section for
// each step. Every button comes from the same step table as the computer's (sceneActions), and every request carries
// the ids the screen showed. The shared pieces below (the scene context, typed boxes, copy) are used by the sections.

/** What a section needs about the open scene. */
export function useScene(): { view: GuidedSceneView; job: GuidedSceneJob | null; actions: GuidedSceneAction[]; busy: boolean; live: boolean; can: (a: GuidedSceneAction) => boolean } | null {
  const view = useGuidedScene((s) => s.view)
  const jobs = useGuidedScene((s) => s.jobs)
  const folder = useGuidedScene((s) => s.folder)
  const openId = useGuidedScene((s) => s.openId)
  const busy = useGuidedScene((s) => s.busy)
  const job = useMemo(() => jobOfScene(jobs, folder, openId, view), [jobs, folder, openId, view])
  const live = isSceneJobLive(job)
  const actions = useMemo(() => (view ? sceneActions(view, job) : []), [view, job])
  if (!view) return null
  return { view, job, actions, busy, live, can: (a) => !busy && actions.includes(a) }
}

export function CopyButton({ text, label = 'Copy' }: { text: string; label?: string }) {
  return (
    <Button
      size="sm"
      variant="ghost"
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(
          () => toast.success('Copied.'),
          () => toast.error('Could not copy.')
        )
      }}
    >
      <Copy size={14} /> {label}
    </Button>
  )
}

/** "Changed on another screen" with Keep mine and Use theirs (11.7). */
export function ConflictNote({ field, keep = 'Keep mine', theirs = 'Use theirs', index = 0 }: { field: DraftField; keep?: string; theirs?: string; index?: number }) {
  const keepMine = useGuidedScene((s) => s.keepMine)
  const useTheirs = useGuidedScene((s) => s.useTheirs)
  return (
    <div className="space-y-2 rounded-xl border border-warn/30 bg-warn/10 p-2.5">
      <p className="text-[13.5px] text-warn-text">Changed on another screen. What you typed is kept.</p>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" onClick={() => keepMine(field, index)}>
          {keep}
        </Button>
        <Button size="sm" variant="ghost" onClick={() => useTheirs(field)}>
          {theirs}
        </Button>
      </div>
    </div>
  )
}

/** A typed box: what the author types is kept in the store (keyed by project, scene and what it belongs to). */
export function DraftArea({
  field,
  index = 0,
  label,
  seed = '',
  rows = 3,
  placeholder,
  disabled,
  maxLength = 4000
}: {
  field: DraftField
  index?: number
  label: string
  seed?: string
  rows?: number
  placeholder?: string
  disabled?: boolean
  maxLength?: number
}) {
  const key = useGuidedScene((s) => draftKey(s.folder ?? '', s.openId ?? '', field, index))
  const d = useGuidedScene((s) => s.drafts[key])
  const setDraft = useGuidedScene((s) => s.setDraft)
  return (
    <div className="space-y-2">
      {d?.conflict && field !== 'answer' && field !== 'extra' && <ConflictNote field={field} index={index} />}
      <Textarea
        aria-label={label}
        rows={rows}
        value={d ? d.text : seed}
        maxLength={maxLength}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => setDraft(field, index, e.target.value, { label })}
      />
    </div>
  )
}

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <section className={cn('space-y-3 rounded-2xl border border-border bg-panel-2 p-3', className)}>{children}</section>
}

export function Line({ children, tone = 'muted' }: { children: ReactNode; tone?: 'muted' | 'warn' | 'danger' | 'faint' }) {
  return <p className={cn('text-[14px]', tone === 'muted' && 'text-muted', tone === 'warn' && 'text-warn-text', tone === 'danger' && 'text-danger-text', tone === 'faint' && 'text-[12.5px] text-faint')}>{children}</p>
}

/** Open the scene's file in the Editor (the Write tab) and leave the sheet. */
export function useOpenInEditor(): () => void {
  const setScene = useUi((s) => s.setScene)
  const setTab = useUi((s) => s.setTab)
  const close = useGuidedScene((s) => s.close)
  const openId = useGuidedScene((s) => s.openId)
  return () => {
    if (!openId) return
    setScene(openId)
    setTab('write')
    close()
  }
}

// ---------------------------------------------------------------------------------------------
// The sheet
// ---------------------------------------------------------------------------------------------

export function SceneSheet() {
  const openId = useGuidedScene((s) => s.openId)
  const close = useGuidedScene((s) => s.close)
  const state = useProject((s) => s.state)
  const found = openId && state ? findScene(state.outline, openId) : null
  const where = openId && state ? sceneWhere(state.outline, openId) : null

  return (
    <>
      <Sheet
        open={openId !== null}
        onOpenChange={(o) => !o && close()}
        full
        title={found ? found.scene.title.trim() || 'Untitled scene' : 'Scene'}
        description={where ?? undefined}
      >
        {openId && <SceneBody />}
      </Sheet>
      <ChangeSheet />
      <VersionsSheet />
      <EarlierSheet />
      <SettingsSheet />
      <ReplySheet />
      <ApproveConflictSheet />
      <OutlineConflictSheet />
    </>
  )
}

function SceneBody() {
  const ctx = useScene()
  const supported = useGuidedScene((s) => s.supported)
  const loading = useGuidedScene((s) => s.viewLoading)
  const loadError = useGuidedScene((s) => s.loadError)
  const loadView = useGuidedScene((s) => s.loadView)
  const notSent = useGuidedScene((s) => s.notSent)
  const dismissNotSent = useGuidedScene((s) => s.dismissNotSent)
  const openId = useGuidedScene((s) => s.openId)!

  if (!supported) return <p className="px-4 pb-6 text-[14px] text-muted">{GUIDED_PHONE_UPDATE_MESSAGE}</p>
  if (!ctx) {
    return loadError ? (
      <div className="space-y-3 px-4 pb-6">
        <Line tone="danger">{loadError}</Line>
        <Button onClick={() => void loadView()}>Try again</Button>
      </div>
    ) : (
      <div className="flex items-center gap-2 px-4 pb-6 text-sm text-faint">
        <Spinner /> {loading ? 'Loading…' : ''}
      </div>
    )
  }
  const { view } = ctx
  const step = view.index?.step ?? null
  const folder = useGuidedScene.getState().folder ?? ''
  const mine = notSent.filter((n) => n.id.startsWith(draftPrefix(folder, openId)))

  return (
    <div className="mx-auto max-w-lg space-y-4 px-4 pb-8">
      <StepFlow view={view} />
      <JobBar />
      {mine.map((n) => (
        <div key={n.id} className="space-y-2 rounded-xl border border-border bg-panel-2 p-3">
          <div className="flex items-center gap-2">
            <p className="min-w-0 flex-1 text-[13.5px] font-medium">Not sent: {n.label}</p>
            <IconButton label="Dismiss" onClick={() => dismissNotSent(n.id)}>
              <X size={16} />
            </IconButton>
          </div>
          <p className="max-h-40 overflow-y-auto text-[13.5px] whitespace-pre-wrap text-muted">{n.text}</p>
          <CopyButton text={n.text} />
        </div>
      ))}
      {view.damaged ? (
        <Damaged message={view.damaged} />
      ) : !sceneUsable(openId) ? (
        <Line tone="warn">{phoneWords(GUIDED_SCENE_BAD_ID_MESSAGE)}</Line>
      ) : step === null || (step === 'questions' && view.rounds.length === 0 && view.index?.plans.length === 0 && view.index?.versions.length === 0) ? (
        <NotStarted />
      ) : step === 'questions' ? (
        <QaSection />
      ) : step === 'plan' ? (
        <PlanSection />
      ) : step === 'drafting' ? (
        <DraftSection />
      ) : step === 'review' ? (
        <ReviewSection />
      ) : (
        <ContinuitySection />
      )}
      {view.damagedParts.length > 0 && <Line tone="faint">Some files of this scene could not be read: {view.damagedParts.join(', ')}. The rest works.</Line>}
    </div>
  )
}

function Damaged({ message }: { message: string }) {
  const openInEditor = useOpenInEditor()
  return (
    <Card>
      <p className="text-[15px] font-medium">The guided file of this scene is damaged</p>
      <Line>{message}</Line>
      <Line tone="faint">Other scenes and the Write tab keep working. Fix or remove the scene's guided folder on the computer.</Line>
      <Button onClick={openInEditor}>Open on the Write tab</Button>
    </Card>
  )
}

function NotStarted() {
  const ctx = useScene()!
  const startQuestions = useGuidedScene((s) => s.startQuestions)
  const skipQuestions = useGuidedScene((s) => s.skipQuestions)
  const reviewFile = useGuidedScene((s) => s.reviewFile)
  const setSettingsOpen = useGuidedScene((s) => s.setSettingsOpen)
  const skipAll = useGuided((s) => (s.story ? guidedSkipQuestions(s.story.setup) : false))
  const openInEditor = useOpenInEditor()
  const { view, can } = ctx
  const hasText = can('reviewFileText')
  return (
    <Card>
      {hasText ? (
        <>
          <p className="text-[15px] font-medium">{GUIDED_SCENE_HAS_TEXT_MESSAGE}</p>
          <Line>It has {counted(view.file.words, 'word')}, written on the Write tab. You can review that text here, or start with questions anyway; the text stays in the file until you approve a version over it.</Line>
          <Button variant="primary" className="w-full" onClick={() => void reviewFile()}>
            Review the text it has
          </Button>
          <Button className="w-full" onClick={openInEditor}>
            Open on the Write tab
          </Button>
          <Button className="w-full" disabled={!can('startQuestions')} onClick={() => void startQuestions()}>
            Start questions anyway
          </Button>
        </>
      ) : (
        <>
          <p className="text-[15px] font-medium">Start this scene</p>
          <Line>{skipAll ? 'Questions are skipped for this story: the AI makes the plan for the scene straight away. Nothing is written until you say so.' : 'The AI asks a few questions first, then shows a plan for the scene. Nothing is written until you say so.'}</Line>
          <Button variant="primary" className="w-full" disabled={!can(skipAll ? 'skipQuestions' : 'startQuestions')} onClick={() => void startQuestions(skipAll)}>
            {skipAll ? 'Start this scene' : 'Start questions'}
          </Button>
        </>
      )}
      {/* With text in the file the button above starts with questions, so the way to the plan stays also when questions are skipped. */}
      {(!skipAll || hasText) && (
        <Button className="w-full" variant={hasText ? 'ghost' : 'secondary'} disabled={!can('skipQuestions')} onClick={() => void skipQuestions()}>
          Skip questions
        </Button>
      )}
      <Button className="w-full" variant="ghost" onClick={() => setSettingsOpen(true)}>
        Scene settings
      </Button>
    </Card>
  )
}

/** Questions → Plan → Draft → Review → Approved, with the scene's place marked. */
function StepFlow({ view }: { view: GuidedSceneView }) {
  const at = flowIndex(view)
  return (
    <ol className="flex flex-wrap gap-1.5" aria-label="Steps">
      {FLOW_STEPS.map((f, i) => (
        <li key={f.step}>
          <Badge tone={i === at ? 'accent' : i < at ? 'ok' : 'neutral'}>
            {i < at && <Check size={11} />} {f.label}
          </Badge>
        </li>
      ))}
    </ol>
  )
}

/** The running job (Stop) or how the last one ended. */
function JobBar() {
  const ctx = useScene()
  const hidden = useGuidedScene((s) => s.hidden)
  const dismissJob = useGuidedScene((s) => s.dismissJob)
  const stop = useGuidedScene((s) => s.stop)
  const setRaw = useGuidedScene((s) => s.setRaw)
  if (!ctx?.job) return null
  const { job, actions } = ctx
  const running = isSceneJobLive(job)
  if (!running && (hidden.includes(job.id) || job.status === 'done')) return null
  return (
    <section className="space-y-2 rounded-2xl border border-border bg-panel-2 p-3" aria-live="polite">
      {running && (
        <div className="flex items-center gap-2">
          <Spinner className="text-accent" />
          <div className="min-w-0 flex-1 text-[14px] font-medium">{sceneJobTitle(job)}</div>
          {actions.includes('stop') && (
            <Button size="sm" onClick={() => void stop()}>
              <Square size={13} /> Stop
            </Button>
          )}
        </div>
      )}
      {job.status === 'stopped' && (
        <div className="flex items-center gap-2">
          <p className="min-w-0 flex-1 text-[14px] text-muted">Stopped.</p>
          <IconButton label="Dismiss" onClick={() => dismissJob(job.id)}>
            <X size={17} />
          </IconButton>
        </div>
      )}
      {job.status === 'error' && (
        <div className="space-y-2">
          <p className="text-[14px] text-danger-text">{job.error ?? 'That did not work.'}</p>
          <div className="flex flex-wrap gap-2">
            {job.raw && (
              <Button size="sm" onClick={() => setRaw({ title: 'The reply', text: job.raw ?? '' })}>
                Show the reply
              </Button>
            )}
            <Button size="sm" variant="ghost" onClick={() => dismissJob(job.id)}>
              Dismiss
            </Button>
          </div>
        </div>
      )}
    </section>
  )
}

function ReplySheet() {
  const raw = useGuidedScene((s) => s.raw)
  const setRaw = useGuidedScene((s) => s.setRaw)
  return (
    <Sheet open={raw !== null} onOpenChange={(o) => !o && setRaw(null)} title={raw?.title ?? ''} footer={raw ? <CopyButton text={raw.text} label="Copy the reply" /> : undefined}>
      {raw?.cut && <p className="px-4 pb-2 text-[12.5px] text-warn">The computer kept only the first part of this reply.</p>}
      <pre className="px-4 pb-4 text-[13px] break-words whitespace-pre-wrap text-muted">{raw?.text}</pre>
    </Sheet>
  )
}

const preview = (text: string, max = 1500): string => (text.length > max ? `${text.slice(0, max).trimEnd()}…` : text)

/** Approve found the scene file changed after the draft began, or unsaved edits on the computer: both values, and the author chooses. */
function ApproveConflictSheet() {
  const conflict = useGuidedScene((s) => s.approveConflict)
  const clear = useGuidedScene((s) => s.clearApproveConflict)
  const approve = useGuidedScene((s) => s.approve)
  const texts = useGuidedScene((s) => s.texts)
  const busy = useGuidedScene((s) => s.busy)
  const openInEditor = useOpenInEditor()
  const mine = conflict ? (texts[conflict.versionId] ?? '') : ''
  return (
    <Sheet
      open={conflict !== null}
      onOpenChange={(o) => !o && clear()}
      title="The scene file changed"
      description={conflict?.message}
      footer={
        <>
          <Button onClick={clear}>Keep the file</Button>
          <Button onClick={openInEditor}>Open on the Write tab</Button>
          {conflict?.canForce && (
            <Button
              variant="danger"
              disabled={busy}
              onClick={() => {
                const { versionId, textHash } = conflict
                clear()
                void approve(true, { versionId, textHash })
              }}
            >
              Use this version
            </Button>
          )}
        </>
      }
    >
      <div className="space-y-3 px-4 pb-4">
        {conflict?.disk && (
          <div className="space-y-1">
            <p className="text-[14px] font-medium">The file now ({counted(conflict.disk.words, 'word')})</p>
            <p className="max-h-40 overflow-y-auto rounded-lg border border-border bg-panel-2 p-2 text-[13.5px] whitespace-pre-wrap text-muted">{preview(conflict.disk.text)}</p>
          </div>
        )}
        <div className="space-y-1">
          <p className="text-[14px] font-medium">This version</p>
          <p className="max-h-40 overflow-y-auto rounded-lg border border-border bg-panel-2 p-2 text-[13.5px] whitespace-pre-wrap text-muted">{preview(mine) || '…'}</p>
        </div>
        <Line tone="faint">{conflict?.canForce ? 'Use this version replaces what is in the file with it.' : 'Fix this on the computer, then approve again.'}</Line>
      </div>
    </Sheet>
  )
}

/** Write this scene found the scene's plan fields changed elsewhere: both values, and the author chooses. */
function OutlineConflictSheet() {
  const conflict = useGuidedScene((s) => s.outlineConflict)
  const clear = useGuidedScene((s) => s.clearOutlineConflict)
  const write = useGuidedScene((s) => s.writeScene)
  const busy = useGuidedScene((s) => s.busy)
  return (
    <Sheet
      open={conflict !== null}
      onOpenChange={(o) => !o && clear()}
      title="The scene was changed elsewhere"
      description={conflict?.message}
      footer={
        <>
          <Button onClick={clear}>Keep what is there</Button>
          <Button
            variant="primary"
            disabled={busy}
            onClick={() => {
              const shown = conflict
              clear()
              if (shown) void write(shown.theirs, shown.planId)
            }}
          >
            Use the plan
          </Button>
        </>
      }
    >
      <div className="space-y-3 px-4 pb-4">
        <div className="space-y-1">
          <p className="text-[14px] font-medium">In the outline now</p>
          <p className="max-h-40 overflow-y-auto rounded-lg border border-border bg-panel-2 p-2 text-[13.5px] whitespace-pre-wrap text-muted">{conflict?.theirs.beats.trim() || 'No beats.'}</p>
        </div>
        <div className="space-y-1">
          <p className="text-[14px] font-medium">The plan would write</p>
          <p className="max-h-40 overflow-y-auto rounded-lg border border-border bg-panel-2 p-2 text-[13.5px] whitespace-pre-wrap text-muted">{conflict?.mine}</p>
        </div>
      </div>
    </Sheet>
  )
}
