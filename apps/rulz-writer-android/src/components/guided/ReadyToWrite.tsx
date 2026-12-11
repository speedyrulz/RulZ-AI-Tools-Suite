import { Check, Circle, Sparkles } from 'lucide-react'
import { useMemo } from 'react'
import { GUIDED_PHONE_UPDATE_MESSAGE, guidedSkipQuestions } from '@shared/guided'
import { readiness } from '@shared/guidedPlan'
import { checkRequest, checkStaleNote, findingLabel, pendingMessage, PLAN_UPDATE_MESSAGE, START_BLOCKED_MESSAGE } from '../../lib/guidedPlan'
import { nextOf, sceneWhere } from '../../lib/guidedScene'
import { cn } from '../../lib/format'
import { useGuided } from '../../stores/guided'
import { planBusy, useGuidedPlan } from '../../stores/guidedPlan'
import { useGuidedScene } from '../../stores/guidedScene'
import { useProject } from '../../stores/project'
import { useUi } from '../../stores/ui'
import { Badge, Button } from '../ui'
import { JobStrip } from './JobStrip'
import { StoryFinishedSection } from './StoryFinishedSection'
import { Header } from './parts'

/** Ready to write: a checklist without AI, Story check with AI, and Start writing (design 10.5, 10.6). */
export function ReadyScreen() {
  const state = useProject((s) => s.state)!
  const story = useGuided((s) => s.story)!
  const docs = useGuided((s) => s.docs)
  const folder = useGuided((s) => s.folder)
  const showChecklist = useGuided((s) => s.showChecklist)
  const showGuide = useGuided((s) => s.showGuide)
  const openTarget = useGuided((s) => s.openTarget)
  const plan = useGuidedPlan((s) => s.plan)
  const supported = useGuidedPlan((s) => s.supported)
  const damaged = useGuidedPlan((s) => s.damaged)
  const busy = useGuidedPlan(planBusy)
  const start = useGuidedPlan((s) => s.start)
  const clearCheck = useGuidedPlan((s) => s.clearCheck)
  const setScene = useUi((s) => s.setScene)
  const setTab = useUi((s) => s.setTab)
  const ready = useMemo(() => readiness({ state, docs, story, plan }), [state, docs, story, plan])
  const pending = pendingMessage(ready.pendingProposals)
  const check = plan?.check ?? null
  const actsCanon = useGuidedPlan((s) => s.actsCanon)
  const staleNote = checkStaleNote(actsCanon, plan, story)
  const canCheck = supported && !damaged && !busy && !!folder

  // S3: the scene loop. A 0.53.0 computer refuses its channels: then S2's Start writing stays (design 11.8).
  const scenesSupported = useGuidedScene((s) => s.supported)
  const scenesLoaded = useGuidedScene((s) => s.listLoaded)
  const list = useGuidedScene((s) => s.list)
  const openScene = useGuidedScene((s) => s.open)
  const loop = scenesLoaded && scenesSupported && list !== null
  const next = useMemo(() => nextOf(state, list), [state, list])
  const target = next?.sceneId ?? ready.start?.sceneId ?? null
  const nextLabel = target ? sceneWhere(state.outline, target) : null
  const finished = loop && !!list?.finished
  const setSettingsOpen = useGuidedScene((s) => s.setSettingsOpen)
  const skipAll = guidedSkipQuestions(story.setup)
  const nextDamaged = !next && !!list && Object.values(list.scenes).some((s) => s.damaged)

  const startWriting = (): void => {
    if (!ready.ready || !ready.start) return
    setScene(ready.start.sceneId)
    setTab('write')
  }
  const startScene = (): void => {
    if (!ready.ready || !target) return
    // With skipQuestions on, Start this scene opens the scene; its own Start makes the plan (12.2).
    void openScene(target)
  }

  return (
    <div className="flex h-full flex-col">
      <Header title="Ready to write" onBack={showChecklist} />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
          <p className="text-[14px] text-muted">Check that the story has what it needs before you start writing.</p>
          <section className="rounded-2xl border border-border bg-panel p-1.5">
            {ready.items.map((item) => (
              <div key={item.id} className="flex min-h-14 items-center gap-3 rounded-xl px-3 py-2">
                <span className={cn('flex size-6 shrink-0 items-center justify-center rounded-full', item.done ? 'bg-ok/15 text-ok' : 'text-faint')}>{item.done ? <Check size={15} /> : <Circle size={15} />}</span>
                <span className="min-w-0 flex-1">
                  <span className="block text-[15px] font-medium">{item.label}</span>
                  {item.why && <span className="block text-[12.5px] text-faint">{item.why}</span>}
                </span>
                {!item.done && (
                  <Button size="sm" variant="outline" onClick={() => void openTarget(item.fix, 'ready')}>
                    Fix it
                  </Button>
                )}
              </div>
            ))}
          </section>
          {pending && (
            <div className="flex items-center gap-2 rounded-xl border border-border bg-panel-2 p-3">
              <p className="min-w-0 flex-1 text-[14px] text-muted">{pending}</p>
              <Button size="sm" onClick={showGuide}>
                Review
              </Button>
            </div>
          )}

          {finished && <StoryFinishedSection />}
          <section className="space-y-3 rounded-2xl border border-border bg-panel p-3">
            <div>
              <h2 className="text-[15px] font-medium">Story check</h2>
              <p className="text-[12.5px] text-faint">The AI reads your plan and lists gaps and contradictions. It changes nothing.</p>
            </div>
            {!supported && <p className="text-[14px] text-muted">{PLAN_UPDATE_MESSAGE}</p>}
            <Button className="w-full" disabled={!canCheck} onClick={() => folder && void start(checkRequest(folder))}>
              <Sparkles size={16} /> Check my story
            </Button>
            <JobStrip />
            {check && (
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <p className="min-w-0 flex-1 text-[12.5px] text-faint">Checked {new Date(check.at).toLocaleString()}</p>
                  <Button size="sm" variant="ghost" onClick={() => void clearCheck()}>
                    Clear
                  </Button>
                </div>
                {staleNote && <p className="text-[12.5px] text-warn">{staleNote}</p>}
                {check.warnings.map((w) => (
                  <p key={w} className="text-[12.5px] text-warn">
                    {w}
                  </p>
                ))}
                {check.findings.length === 0 && <p className="text-[14px] text-muted">No gaps or contradictions found.</p>}
                {check.findings.map((f, i) => (
                  <div key={i} className="space-y-1.5 rounded-xl border border-border bg-panel-2 p-2.5">
                    <div className="flex items-center gap-2">
                      <Badge tone={f.kind === 'gap' ? 'warn' : 'danger'}>{findingLabel(f.kind)}</Badge>
                      {f.where && <span className="min-w-0 flex-1 truncate text-[12.5px] text-faint">{f.where}</span>}
                    </div>
                    <p className="text-[14px] whitespace-pre-wrap">{f.text}</p>
                    {f.open && (
                      <Button size="sm" onClick={() => void openTarget(f.open!, 'ready')}>
                        Open
                      </Button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
      <div className="space-y-2 border-t border-border px-4 py-3">
        {loop ? (
          <>
            {nextLabel && <p className="text-center text-[14px] text-muted">Next: {nextLabel}</p>}
            {nextDamaged && <p className="text-center text-[12.5px] text-warn">A scene's guided file is damaged. Open it from the chapter guide.</p>}
            <Button variant="primary" className="w-full" disabled={!ready.ready || !target} onClick={startScene}>
              Start this scene{skipAll ? ' (no questions)' : ''}
            </Button>
            <Button className="w-full" variant="ghost" onClick={() => setSettingsOpen(true)}>
              Scene settings
            </Button>
              <Button className="w-full" variant="ghost" disabled={!ready.ready || !ready.start} onClick={startWriting}>
              Write in the Editor instead
            </Button>
          </>
        ) : (
          <>
            {scenesLoaded && !scenesSupported && <p className="text-center text-[12.5px] text-faint">{GUIDED_PHONE_UPDATE_MESSAGE}</p>}
            <Button variant="primary" className="w-full" disabled={!ready.ready || !ready.start} onClick={startWriting}>
              Start writing
            </Button>
          </>
        )}
        {!ready.ready && <p className="text-center text-[12.5px] text-faint">{START_BLOCKED_MESSAGE}</p>}
      </div>
    </div>
  )
}
