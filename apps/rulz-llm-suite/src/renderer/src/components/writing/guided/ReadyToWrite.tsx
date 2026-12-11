import { ArrowRight, Circle, CircleCheck, PenLine } from 'lucide-react'
import { useEffect, useMemo } from 'react'
import { readiness } from '@shared/guidedPlan'
import { START_BLOCKED_TEXT, canStartWriting, pendingText } from '../../../lib/guidedPlanView'
import { locationLabel, sceneLocation } from '../../../lib/guidedSceneView'
import { useGuided } from '../../../stores/guided'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { useGuidedScene } from '../../../stores/guidedScene'
import { useNovel } from '../../../stores/novel'
import { Button } from '../../ui'
import { PlanJobPanel } from './ChapterGuide'
import { JobStrip } from './JobStrip'
import { StoryCheck } from './StoryCheck'
import { StoryFinished } from './StoryFinished'

/** Which scene Start writing opens: "Chapter 2, Scene 1: Title". */
export function NextSceneLine() {
  const next = useGuidedScene((s) => s.list?.next ?? null)
  const outline = useNovel((s) => s.state?.outline ?? null)
  const loc = next ? sceneLocation(outline, next.sceneId) : null
  if (!next || !loc) return null
  return (
    <p className="text-[13px] text-body">
      Next scene: {locationLabel(loc)}, {loc.title}.{' '}
      <button type="button" className="text-link hover:underline" onClick={() => useGuided.getState().openScene(next.sceneId)}>
        Open it
      </button>
    </p>
  )
}

/** Ready to write: what is still missing (no AI), the optional Story check, and Start writing. */
export function ReadyToWrite() {
  const state = useNovel((s) => s.state)
  const story = useGuided((s) => s.story)
  const docs = useGuided((s) => s.docs)
  const plan = useGuided((s) => s.plan)
  const result = useMemo(() => (state && story ? readiness({ state, docs, story, plan }) : null), [state, docs, story, plan])
  if (!result) return null
  const canStart = canStartWriting(result)
  const waiting = pendingText(result.pendingProposals)
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-2xl space-y-4 px-6 py-6">
        <div className="space-y-1">
          <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">Ready to write</h2>
          <p className="text-[13px] text-muted">What a story needs before the writing starts. This list does not use AI.</p>
        </div>
        <ul className="space-y-2" aria-label="Before you start">
          {result.items.map((item) => (
            <li key={item.id} className="flex items-center gap-3 rounded-xl border border-border bg-panel px-3 py-2.5">
              {item.done ? <CircleCheck size={18} className="shrink-0 text-ok" aria-label="Done" /> : <Circle size={18} className="shrink-0 text-warn" aria-label="Not done" />}
              <div className="min-w-0 flex-1">
                <div className="text-[13px] font-medium">{item.label}</div>
                {item.why && <div className="text-xs text-faint">{item.why}</div>}
              </div>
              {!item.done && (
                <Button size="sm" onClick={() => useGuidedPlan.getState().openTarget(item.fix)}>
                  Fix it
                </Button>
              )}
            </li>
          ))}
        </ul>
        {waiting && (
          <p role="status" className="text-[13px] text-body">
            {waiting} They never block you; accept or reject them in the Chapter guide.{' '}
            <button type="button" className="text-link hover:underline" onClick={() => useGuided.getState().openChapters()}>
              Open the Chapter guide
            </button>
          </p>
        )}
        <div className="flex flex-wrap items-center gap-3">
          <Button variant="primary" size="lg" disabled={!canStart} onClick={() => useGuided.getState().openWrite()}>
            <PenLine size={18} aria-hidden /> Start writing
          </Button>
          {!canStart && <span className="text-[13px] text-faint">{START_BLOCKED_TEXT}</span>}
        </div>
        <NextSceneLine />
        <JobStrip />
        <PlanJobPanel />
        <StoryCheck />
      </div>
    </div>
  )
}

/** What Start writing opens: the scene loop of the next scene (the first one that is not approved). */
export function WritePane() {
  const state = useNovel((s) => s.state)
  const story = useGuided((s) => s.story)
  const docs = useGuided((s) => s.docs)
  const plan = useGuided((s) => s.plan)
  const list = useGuidedScene((s) => s.list)
  const listError = useGuidedScene((s) => s.listError)
  const start = useMemo(() => (state && story ? readiness({ state, docs, story, plan }).start : null), [state, docs, story, plan])
  const next = list?.next ?? null
  useEffect(() => {
    if (next) useGuided.getState().openScene(next.sceneId)
  }, [next])
  return (
    <div className="mx-auto flex h-full max-w-xl flex-col items-start justify-center gap-4 px-6 py-10">
      <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">Write</h2>
      {!list && !listError && <p className="text-[13px] text-muted">Finding the next scene.</p>}
      {listError && <p role="alert" className="text-[13px] text-danger-text">{listError}</p>}
      {list && !next && list.finished && <p className="text-[13px] text-muted">Every scene of the planned chapters is approved. Plan the next chapter in the Chapter guide, or read the story in the Editor.</p>}
      {list && !next && list.finished && <StoryFinished />}
      {list && !next && !list.finished && <p className="text-[13px] text-muted">The next scene cannot be chosen: a scene&apos;s guided file is damaged. Open the Chapter guide to find it, or write in the Editor.</p>}
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => useGuided.getState().openChapters()}>Chapter guide</Button>
        <Button variant="primary" onClick={() => void useGuided.getState().openInEditor(start?.sceneId ?? null)}>
          Open in the Editor <ArrowRight size={16} aria-hidden />
        </Button>
      </div>
    </div>
  )
}
