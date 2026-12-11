import { FolderOpen, ListTree, Plus, Sparkles, TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { GUIDED_ACT_ORDER_WARNING, type GuidedPlanJob } from '@shared/guided'
import { actGuideOf } from '@shared/guidedPlan'
import { invoke } from '../../../lib/api'
import { actHeadings, startedSceneIds } from '../../../lib/guidedActsView'
import { chapterRows, isPlanRunning, planJobLabel, remainingToPlan, retryRequestOf } from '../../../lib/guidedPlanView'
import { activeJobOf, activePlanJobOf, useGuided } from '../../../stores/guided'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { useGuidedScene } from '../../../stores/guidedScene'
import { useNovel } from '../../../stores/novel'
import { Button } from '../../ui'
import { NameDialog } from '../common'
import { ChapterRow } from './ChapterRow'
import { ChaptersProposal } from './ChaptersProposal'
import { JobStrip } from './JobStrip'
import { PlanDialog } from './PlanDialog'

/** Path of plan.json with the separator the folder uses, for Show in folder. */
function planFilePath(folder: string): string {
  const sep = folder.includes('\\') ? '\\' : '/'
  return [folder.replace(/[\\/]+$/, ''), '.rulz', 'guided', 'plan.json'].join(sep)
}

/**
 * Planning jobs that ended: a reply that could not be used (raw text, Retry), chapters Plan all remaining could not plan, and
 * a stop that kept some plans. A job that ended with nothing to say is forgotten at once.
 */
export function PlanJobPanel() {
  const jobs = useGuided((s) => s.planJobs)
  const folder = useGuided((s) => s.folder)
  const outline = useNovel((s) => s.state?.outline ?? null)
  const requests = useGuidedPlan((s) => s.requests)
  const finished = useMemo(() => Object.values(jobs).filter((j) => !isPlanRunning(j)), [jobs])
  // A finished Suggest acts job says everything on its own card (the warnings are on it), so its panel is not shown.
  const quiet = (j: GuidedPlanJob): boolean => j.status === 'done' && (j.kind === 'planActs' || (j.warnings.length === 0 && j.failed.length === 0 && !j.error))
  const stoppedQuiet = (j: GuidedPlanJob): boolean => j.status === 'stopped' && j.proposalIds.length === 0
  useEffect(() => {
    for (const j of finished) if (quiet(j) || stoppedQuiet(j)) useGuidedPlan.getState().dismissJob(j)
  }, [finished])
  const shown = finished.filter((j) => !quiet(j) && !stoppedQuiet(j) && j.folder === folder)
  if (shown.length === 0) return null
  const chapterName = (id: string): string => {
    const i = outline ? outline.chapters.findIndex((c) => c.id === id) : -1
    return i >= 0 ? `Chapter ${i + 1}` : 'A chapter'
  }
  return (
    <div className="space-y-2">
      {shown.map((j) => (
        <div key={j.id} role={j.status === 'error' ? 'alert' : 'status'} className={j.status === 'error' ? 'space-y-2 rounded-xl border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text' : 'space-y-2 rounded-xl border border-border bg-panel-2 p-3 text-[13px] text-body'}>
          {j.status === 'error' && <p>{j.error ?? 'The reply could not be used.'}</p>}
          {j.status === 'stopped' && <p>Stopped. {j.proposalIds.length === 1 ? 'One plan' : `${j.proposalIds.length} plans`} made so far wait for your answer.</p>}
          {j.status === 'done' && <p>{planJobLabel(j, outline).replace(/\.$/, '')}: finished.</p>}
          {j.warnings.map((w, i) => (
            <p key={i}>{w}</p>
          ))}
          {j.failed.length > 0 && (
            <div className="space-y-1">
              <p>These chapters could not be planned:</p>
              <ul className="list-disc pl-5">
                {j.failed.map((f) => (
                  <li key={f.chapterId}>
                    {chapterName(f.chapterId)}: {f.error}
                  </li>
                ))}
              </ul>
              <p className="text-xs">Press Plan all remaining again to try them again; chapters that are planned or waiting are skipped.</p>
            </div>
          )}
          {j.status === 'error' && j.text && <pre className="max-h-48 overflow-auto rounded-lg bg-panel-2 p-2 font-mono text-xs break-words whitespace-pre-wrap text-body">{j.text}</pre>}
          <div className="flex gap-2">
            {j.status === 'error' && retryRequestOf(j, requests[j.id]) && (
              <Button size="sm" onClick={() => void useGuidedPlan.getState().retryJob(j)}>
                Retry
              </Button>
            )}
            <Button size="sm" variant="ghost" onClick={() => useGuidedPlan.getState().dismissJob(j)}>
              Dismiss
            </Button>
          </div>
        </div>
      ))}
    </div>
  )
}

/** The chapter guide: the outline's chapters with their scenes, waiting plans, and the Plan buttons. */
export function ChapterGuide() {
  const outline = useNovel((s) => s.state?.outline ?? null)
  const words = useNovel((s) => s.state?.words)
  const blocked = useNovel((s) => s.state?.blocked ?? null)
  const folder = useGuided((s) => s.folder)
  const story = useGuided((s) => s.story)
  const plan = useGuided((s) => s.plan)
  const planDamaged = useGuided((s) => s.planDamaged)
  const busy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const starting = useGuidedPlan((s) => s.starting)
  const [adding, setAdding] = useState(false)
  const rows = useMemo(() => (outline && words ? chapterRows(outline, words, plan) : []), [outline, words, plan])
  const guide = useMemo(() => actGuideOf(plan), [plan])
  const sceneList = useGuidedScene((s) => s.list)
  const grouped = useMemo(() => (guide && outline && words ? actHeadings(guide, outline, words, startedSceneIds(sceneList)) : null), [guide, outline, words, sceneList])
  const remaining = useMemo(() => (outline && words ? remainingToPlan(outline, words, plan) : []), [outline, words, plan])
  if (!outline || !words || !story || !folder) return null
  const none = rows.every((r) => r.state === 'blank')
  const off = !!blocked || !!planDamaged || busy || starting
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-4 px-6 py-6">
        <div className="space-y-1">
          <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">Chapter guide</h2>
          <p className="text-[13px] text-muted">
            The chapters and scenes of your story, the same ones the Editor shows. Plan them with AI help, then change anything in place. Nothing is added until you accept a plan.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Planning">
          <Button variant={none ? 'primary' : 'secondary'} disabled={off} onClick={() => useGuidedPlan.getState().openDialog({ kind: 'chapters', chapterId: null })}>
            <ListTree size={16} aria-hidden /> Plan chapters
          </Button>
          {story.setup.planning === 'full' && (
            <Button
              disabled={off || remaining.length === 0}
              title={remaining.length === 0 ? 'Every chapter already has a scene list or one waiting for your answer.' : undefined}
              onClick={() => useGuidedPlan.getState().openDialog({ kind: 'all', chapterId: null })}
            >
              <Sparkles size={16} aria-hidden /> Plan all remaining
            </Button>
          )}
          <Button variant="ghost" disabled={!!blocked} onClick={() => setAdding(true)}>
            <Plus size={16} aria-hidden /> Add chapter
          </Button>
        </div>
        <JobStrip />
        <PlanJobPanel />

        {planDamaged && (
          <div role="alert" className="space-y-2 rounded-xl border border-danger-border bg-danger-bg p-3 text-[13px] text-danger-text">
            <p className="flex items-start gap-2 font-medium">
              <TriangleAlert size={16} className="mt-0.5 shrink-0" aria-hidden /> The plan file is damaged
            </p>
            <p>{planDamaged}</p>
            <p>Nothing was changed or reset. Planning, Accept and Reject are off until the file is fixed or removed. Editing the chapters below works as before.</p>
            <Button size="sm" onClick={() => void invoke('shell:showItem', planFilePath(folder))}>
              <FolderOpen size={14} aria-hidden /> Show in folder
            </Button>
          </div>
        )}

        {plan?.chapters && <ChaptersProposal proposal={plan.chapters} />}

        {none && !plan?.chapters ? (
          <div className="rounded-xl border border-dashed border-border bg-panel px-4 py-6 text-center text-[13px] text-muted">
            No chapters yet. Press Plan chapters to have the AI propose them, or add one yourself.
          </div>
        ) : grouped ? (
          <div className="space-y-5">
            {grouped.outOfOrder && (
              <p role="status" className="text-[13px] text-warn-text">
                {GUIDED_ACT_ORDER_WARNING}
              </p>
            )}
            {grouped.headings.map((h) => (
              <section key={h.group.act?.id ?? 'other'} className="space-y-2" aria-label={h.title}>
                <div className="space-y-0.5 border-b border-border pb-1.5">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h3 className="text-[13px] font-semibold">{h.title}</h3>
                    {h.count && <span className="text-xs text-faint tabular-nums">{h.count}</span>}
                  </div>
                  {h.summary && <p className="text-xs text-faint">{h.summary}</p>}
                </div>
                {h.group.chapterIds.length === 0 ? (
                  <p className="text-xs text-faint">No chapters in this act yet.</p>
                ) : (
                  <ol className="space-y-3" aria-label={`Chapters, ${h.title}`}>
                    {h.group.chapterIds.map((id) => {
                      const info = rows.find((r) => r.chapter.id === id)
                      return info ? <ChapterRow key={id} info={info} total={rows.length} /> : null
                    })}
                  </ol>
                )}
              </section>
            ))}
          </div>
        ) : (
          <ol className="space-y-3" aria-label="Chapters">
            {rows.map((info) => (
              <ChapterRow key={info.chapter.id} info={info} total={rows.length} />
            ))}
          </ol>
        )}
      </div>
      <PlanDialog />
      <NameDialog open={adding} onOpenChange={setAdding} title="Add chapter" label="Title" confirm="Add" onSubmit={(title) => void useNovel.getState().addChapter(title)} />
    </div>
  )
}
