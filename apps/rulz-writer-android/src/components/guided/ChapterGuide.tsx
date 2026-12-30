import { ArrowDown, ArrowUp, ChevronDown, ChevronRight, Ellipsis, ListPlus, Pencil, Plus, Sparkles, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { toast } from 'sonner'
import type { NovelScene } from '@shared/novel'
import { findScene } from '@shared/novelOutline'
import { GUIDED_ACT_ORDER_WARNING } from '@shared/guided'
import { actGuideOf, sceneRangeLabel, type chapterSceneRange, type GuidedChapterState } from '@shared/guidedPlan'
import { sceneFieldsOf } from '../../lib/guidedForm'
import {
  canPlanScenes,
  canRedo,
  chapterGuideActs,
  chapterInfos,
  chapterRangeView,
  draftedIds,
  PLAN_UPDATE_MESSAGE,
  planDefaults,
  remainingChapters,
  startedIds,
  removeAsk,
  STATE_LABELS,
  writtenNote,
  type ChapterInfo
} from '../../lib/guidedPlan'
import { continuityMark, sceneWhere, stepMark } from '../../lib/guidedScene'
import { addSceneOps, moveChapterOps, moveSceneOps } from '../../lib/outlineOps'
import { cn, counted } from '../../lib/format'
import { useGuided } from '../../stores/guided'
import { planBusy, useGuidedPlan } from '../../stores/guidedPlan'
import { useGuidedScene } from '../../stores/guidedScene'
import { useProject } from '../../stores/project'
import { useUi } from '../../stores/ui'
import { Badge, Button, IconButton, Sheet } from '../ui'
import { ChapterActSheet } from './ChapterActSheet'
import { ChapterScenesSheet } from './ChapterScenesSheet'
import { ChapterEditSheet, SceneEditSheet } from './EditSheets'
import { JobStrip } from './JobStrip'
import { Header } from './parts'
import { PlanSheet, type PlanAsk } from './PlanSheet'
import { ChaptersProposalCard, RedoCard, ScenesProposalCard } from './Proposals'

const STATE_TONE: Record<GuidedChapterState, 'neutral' | 'warn' | 'ok' | 'accent'> = { written: 'ok', planned: 'accent', unplanned: 'warn', blank: 'neutral' }

type Menu = { kind: 'chapter'; id: string } | { kind: 'scene'; id: string } | null
type Confirm = { kind: 'chapter'; id: string } | { kind: 'scene'; id: string } | null

/** The chapter guide: the outline as chapter cards, with the AI's proposals waiting for approval (design 10.4, 10.6). */
export function ChapterGuideScreen() {
  const state = useProject((s) => s.state)!
  const patch = useProject((s) => s.patchOutline)
  const story = useGuided((s) => s.story)
  const showChecklist = useGuided((s) => s.showChecklist)
  const supported = useGuidedPlan((s) => s.supported)
  const damaged = useGuidedPlan((s) => s.damaged)
  const plan = useGuidedPlan((s) => s.plan)
  const intent = useGuidedPlan((s) => s.intent)
  const setIntent = useGuidedPlan((s) => s.setIntent)
  const busy = useGuidedPlan(planBusy)
  const [open, setOpen] = useState<Set<string>>(new Set())
  const [menu, setMenu] = useState<Menu>(null)
  const [confirm, setConfirm] = useState<Confirm>(null)
  const [ask, setAsk] = useState<PlanAsk | null>(null)
  const [editChapter, setEditChapter] = useState<string | null>(null)
  const [editScene, setEditScene] = useState<string | null>(null)
  const sceneList = useGuidedScene((s) => s.list)
  const drafted = useMemo(() => draftedIds(sceneList), [sceneList])
  const infos = useMemo(() => chapterInfos(state, plan, drafted), [state, plan, drafted])
  const remaining = remainingChapters(infos)
  const size = planDefaults(story)
  const planning = supported && !damaged
  const sceneRanges = useGuidedPlan((s) => s.sceneRanges)
  const [scenesFor, setScenesFor] = useState<string | null>(null)
  const [actFor, setActFor] = useState<string | null>(null)
  // 0.59.0: with an act guide (and a computer that knows it) the chapters sit under act headings.
  const actsCanon = useGuidedPlan((s) => s.actsCanon)
  const guide = useMemo(() => (actsCanon && !damaged ? actGuideOf(plan) : null), [actsCanon, damaged, plan])
  // The act counts treat a scene with a version, a submitted round or an approval as started, as the computer does.
  const started = useMemo(() => startedIds(sceneList), [sceneList])
  const grouped = useMemo(() => (guide ? chapterGuideActs(guide, state.outline, state.words, started) : null), [guide, state.outline, state.words, started])
  /** A chapter's scene range: its own, else the story's; null on a computer without scene ranges. */
  const rangeOf = (chapterId: string): ReturnType<typeof chapterSceneRange> | null => chapterRangeView(sceneRanges, plan, damaged, story, chapterId)
  /** The Plan scenes sheet for a chapter: From / To start at its range (this run only); an older computer gets the count. */
  const scenesAsk = (chapterId: string, chapterTitle: string): PlanAsk => {
    const r = rangeOf(chapterId)
    return { kind: 'scenes', chapterId, chapterTitle, count: size.scenesPerChapter, ...(r ? sceneFieldsOf(r.range) : {}), note: '' }
  }
  const noChapters = infos.every((i) => i.state === 'blank')
  // S3: an approved scene whose continuity is blocked, failed or only partly saved holds nothing back; it shows as a line with a link (11.7).
  const sceneLoop = useGuidedScene((s) => s.supported) && sceneList !== null
  const openScene = useGuidedScene((s) => s.open)
  const setSettingsOpen = useGuidedScene((s) => s.setSettingsOpen)
  const sceneLines = useMemo(
    () =>
      sceneLoop && sceneList
        ? Object.values(sceneList.scenes).flatMap((s) => {
            const m = continuityMark(s)
            if (!m || m.tone === 'neutral' || m.tone === 'accent') return []
            const where = sceneWhere(state.outline, s.sceneId)
            return where ? [{ sceneId: s.sceneId, where, label: m.label }] : []
          })
        : [],
    [sceneLoop, sceneList, state.outline]
  )

  const toggle = (id: string): void =>
    setOpen((s) => {
      const next = new Set(s)
      if (!next.delete(id)) next.add(id)
      return next
    })

  // Fix it and Open buttons elsewhere land here with what to show.
  useEffect(() => {
    if (!intent) return
    setIntent(null)
    if (intent.chapterId) {
      setOpen((s) => new Set(s).add(intent.chapterId!))
      const info = infos.find((i) => i.chapter.id === intent.chapterId)
      if (intent.action === 'planScenes' && info && canPlanScenes(info) && planning) {
        setAsk(scenesAsk(info.chapter.id, info.chapter.title))
      }
    }
    if (intent.action === 'planChapters' && planning) setAsk({ kind: 'chapters', count: size.chapters, note: '' })
    if (intent.sceneId) setTimeout(() => document.getElementById(`scene-${intent.sceneId}`)?.scrollIntoView({ block: 'center' }), 50)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [intent])

  const run = async (ops: ReturnType<typeof moveChapterOps>): Promise<void> => {
    if (ops) await patch(ops)
  }
  const menuChapter = menu?.kind === 'chapter' ? infos.find((i) => i.chapter.id === menu.id) : undefined
  const menuScene = menu?.kind === 'scene' ? findScene(state.outline, menu.id) : null
  const confirmChapter = confirm?.kind === 'chapter' ? infos.find((i) => i.chapter.id === confirm.id) : undefined
  const confirmScene = confirm?.kind === 'scene' ? findScene(state.outline, confirm.id) : null

  const addScene = async (chapterId: string): Promise<void> => {
    const made = addSceneOps(chapterId, '')
    if (await patch(made.ops)) {
      setOpen((s) => new Set(s).add(chapterId))
      setEditScene(made.sceneId)
    }
  }
  const remove = async (): Promise<void> => {
    const c = confirm
    setConfirm(null)
    if (!c) return
    const ok = c.kind === 'chapter' ? await useProject.getState().deleteChapter(c.id) : await useProject.getState().deleteScene(c.id)
    if (ok) toast.success('Moved to the trash.')
  }
  const povName = (scene: NovelScene): string | null => (scene.pov ? (state.bible.find((e) => e.id === scene.pov)?.name ?? null) : null)
  const card = (info: ChapterInfo) => (
    <ChapterCard
      key={info.chapter.id}
      info={info}
      scenes={rangeOf(info.chapter.id)}
      count={infos.length}
      expanded={open.has(info.chapter.id)}
      onToggle={() => toggle(info.chapter.id)}
      onMenu={() => setMenu({ kind: 'chapter', id: info.chapter.id })}
      onScene={(id) => setEditScene(id)}
      onSceneMenu={(id) => setMenu({ kind: 'scene', id })}
      onAddScene={() => void addScene(info.chapter.id)}
      povName={povName}
      words={state.words}
    />
  )
  const infoById = new Map(infos.map((i) => [i.chapter.id, i]))

  return (
    <div className="flex h-full flex-col">
      <Header title="Chapter guide" onBack={showChecklist} />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
          <p className="text-[14px] text-muted">The plan for your story, chapter by chapter. It is the same outline the Write tab uses. What the AI plans waits here until you accept it.</p>
          {!supported && <p className="rounded-xl border border-border bg-panel-2 p-3 text-[14px] text-muted">{PLAN_UPDATE_MESSAGE}</p>}
          {supported && damaged && (
            <p className="rounded-xl border border-danger-border bg-danger-bg p-3 text-[14px] text-danger-text">
              The plan file is damaged ({damaged}) Planning, Accept and Reject are off until it is fixed on the computer. The outline below still works.
            </p>
          )}
          <div className="flex flex-wrap gap-2">
            <Button variant={noChapters ? 'primary' : 'secondary'} disabled={!planning || busy} onClick={() => setAsk({ kind: 'chapters', count: size.chapters, note: '' })}>
              <Sparkles size={16} /> Plan chapters
            </Button>
            {story?.setup.planning === 'full' && (
              <Button disabled={!planning || busy || remaining.length === 0} onClick={() => setAsk({ kind: 'all', remaining: remaining.length, note: '' })}>
                <Sparkles size={16} /> Plan all remaining
              </Button>
            )}
          </div>
          {sceneLoop && (
            <Button variant="ghost" onClick={() => setSettingsOpen(true)}>
              Scene settings
            </Button>
          )}
          <JobStrip />
          {sceneLines.map((l) => (
            <div key={l.sceneId} className="flex items-center gap-2 rounded-xl border border-border bg-panel-2 p-3">
              <p className="min-w-0 flex-1 text-[14px] text-muted">
                {l.where}: {l.label.toLowerCase()}
              </p>
              <Button size="sm" onClick={() => void openScene(l.sceneId)}>
                Open
              </Button>
            </div>
          ))}
          {plan?.chapters && <ChaptersProposalCard proposal={plan.chapters} />}
          {noChapters && <p className="py-4 text-center text-[14px] text-faint">{infos.length === 0 ? 'No chapters yet. Plan them with the AI, or add them on the Write tab.' : 'No chapters planned yet. Plan them with the AI, or write them on the Write tab.'}</p>}
          {grouped ? (
            <>
              {grouped.outOfOrder && <p className="rounded-xl border border-border bg-panel-2 p-3 text-[13.5px] text-warn-text">{GUIDED_ACT_ORDER_WARNING}</p>}
              {grouped.headings.map((h) => (
                <section key={h.other ? 'other' : h.name} className="space-y-3" aria-label={h.name}>
                  <div className="px-1">
                    <h2 className="text-[15px] font-medium">{h.name}</h2>
                    {h.caption && <p className="text-[12.5px] text-faint">{h.caption}</p>}
                    {h.summary && <p className="text-[13px] text-muted">{h.summary}</p>}
                  </div>
                  {h.chapterIds.map((id) => infoById.get(id)).map((info) => (info ? card(info) : null))}
                </section>
              ))}
            </>
          ) : (
            infos.map(card)
          )}
        </div>
      </div>

      <PlanSheet ask={ask} setAsk={setAsk} />
      {actFor && guide && <ChapterActSheet key={actFor} chapterId={actFor} guide={guide} onClose={() => setActFor(null)} />}
      {scenesFor && <ChapterScenesSheet key={scenesFor} chapterId={scenesFor} title={infos.find((i) => i.chapter.id === scenesFor)?.chapter.title ?? ''} onClose={() => setScenesFor(null)} />}
      {editChapter && <ChapterEditSheet key={editChapter} chapterId={editChapter} onClose={() => setEditChapter(null)} />}
      {editScene && <SceneEditSheet key={editScene} sceneId={editScene} onClose={() => setEditScene(null)} />}

      <Sheet open={!!menuChapter} onOpenChange={(o) => !o && setMenu(null)} title={menuChapter?.chapter.title ?? ''} description={menuChapter ? `Chapter ${menuChapter.index + 1}` : ''}>
        {menuChapter && (
          <div className="space-y-3 px-4 pb-5">
            {menuChapter.state === 'written' && <p className="text-[13px] text-muted">{writtenNote(menuChapter)}</p>}
            <div className="grid grid-cols-2 gap-2">
              <Button onClick={() => (setMenu(null), setEditChapter(menuChapter.chapter.id))}>
                <Pencil size={16} /> Edit
              </Button>
              <Button onClick={() => (setMenu(null), void addScene(menuChapter.chapter.id))}>
                <Plus size={16} /> Add scene
              </Button>
              <Button disabled={!moveChapterOps(state.outline, menuChapter.chapter.id, -1)} onClick={() => void run(moveChapterOps(state.outline, menuChapter.chapter.id, -1))}>
                <ArrowUp size={16} /> Move up
              </Button>
              <Button disabled={!moveChapterOps(state.outline, menuChapter.chapter.id, 1)} onClick={() => void run(moveChapterOps(state.outline, menuChapter.chapter.id, 1))}>
                <ArrowDown size={16} /> Move down
              </Button>
              <Button
                disabled={!planning || busy || !canPlanScenes(menuChapter)}
                onClick={() => (setMenu(null), setAsk(scenesAsk(menuChapter.chapter.id, menuChapter.chapter.title)))}
              >
                <Sparkles size={16} /> {menuChapter.state === 'planned' ? 'Plan scenes again' : 'Plan scenes'}
              </Button>
              {guide && (
                <Button onClick={() => (setMenu(null), setActFor(menuChapter.chapter.id))}>
                  Act…
                </Button>
              )}
              {sceneRanges && menuChapter.state !== 'written' && (
                <Button disabled={!planning} onClick={() => (setMenu(null), setScenesFor(menuChapter.chapter.id))}>
                  Scenes per chapter...
                </Button>
              )}
              <Button
                disabled={!planning || busy || !canRedo(menuChapter)}
                onClick={() => (setMenu(null), setAsk({ kind: 'redo', chapterId: menuChapter.chapter.id, chapterTitle: menuChapter.chapter.title, note: '' }))}
              >
                <Sparkles size={16} /> Redo with a note
              </Button>
              <Button variant="danger" className="col-span-2" onClick={() => (setMenu(null), setConfirm({ kind: 'chapter', id: menuChapter.chapter.id }))}>
                <Trash2 size={16} /> Remove chapter
              </Button>
            </div>
          </div>
        )}
      </Sheet>

      <Sheet open={!!menuScene} onOpenChange={(o) => !o && setMenu(null)} title={menuScene?.scene.title ?? ''} description="Scene">
        {menuScene && menu?.kind === 'scene' && (
          <div className="grid grid-cols-2 gap-2 px-4 pb-5">
            <Button className="col-span-2" onClick={() => (setMenu(null), setEditScene(menuScene.scene.id))}>
              <Pencil size={16} /> Edit
            </Button>
            <Button disabled={!moveSceneOps(state.outline, menuScene.scene.id, -1)} onClick={() => void run(moveSceneOps(state.outline, menuScene.scene.id, -1))}>
              <ArrowUp size={16} /> Move up
            </Button>
            <Button disabled={!moveSceneOps(state.outline, menuScene.scene.id, 1)} onClick={() => void run(moveSceneOps(state.outline, menuScene.scene.id, 1))}>
              <ArrowDown size={16} /> Move down
            </Button>
            <Button variant="danger" className="col-span-2" disabled={menuScene.chapter.scenes.length < 2} onClick={() => (setMenu(null), setConfirm({ kind: 'scene', id: menuScene.scene.id }))}>
              <Trash2 size={16} /> Remove scene
            </Button>
            {menuScene.chapter.scenes.length < 2 && <p className="col-span-2 text-[12.5px] text-faint">A chapter always keeps at least one scene.</p>}
          </div>
        )}
      </Sheet>

      <Sheet
        open={!!confirm}
        onOpenChange={(o) => !o && setConfirm(null)}
        title={confirmChapter ? `Remove “${confirmChapter.chapter.title}”?` : confirmScene ? `Remove “${confirmScene.scene.title}”?` : ''}
        footer={
          <>
            <Button onClick={() => setConfirm(null)}>Cancel</Button>
            <Button variant="danger" onClick={() => void remove()}>
              Move to trash
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">
          {confirmChapter
            ? removeAsk(confirmChapter)
            : confirmScene
              ? `The scene goes to the project trash on the computer. You can restore it from Trash.${(state.words[`manuscript/${confirmScene.scene.file}`] ?? 0) > 0 ? ` It has ${(state.words[`manuscript/${confirmScene.scene.file}`] ?? 0).toLocaleString('en-US')} written words.` : ''}`
              : ''}
        </p>
      </Sheet>
    </div>
  )
}

function ChapterCard({
  info,
  scenes,
  count,
  expanded,
  onToggle,
  onMenu,
  onScene,
  onSceneMenu,
  onAddScene,
  povName,
  words
}: {
  info: ChapterInfo
  /** The chapter's scene range (own or the story's); null on a computer without scene ranges. */
  scenes: { range: { min: number; max: number }; own: boolean } | null
  count: number
  expanded: boolean
  onToggle: () => void
  onMenu: () => void
  onScene: (id: string) => void
  onSceneMenu: (id: string) => void
  onAddScene: () => void
  povName: (scene: NovelScene) => string | null
  words: Record<string, number>
}) {
  const { chapter } = info
  // S3: step marks and the scene loop (a 0.53.0 computer refuses its channels: no marks, no loop, S2 as it was).
  const list = useGuidedScene((s) => s.list)
  const scenesSupported = useGuidedScene((s) => s.supported)
  const loop = scenesSupported && list !== null
  const openScene = useGuidedScene((s) => s.open)
  const setScene = useUi((s) => s.setScene)
  const setTab = useUi((s) => s.setTab)
  const onWrite = (id: string): void => void openScene(id)
  const onEditor = (id: string): void => {
    setScene(id)
    setTab('write')
  }
  const title = chapter.title.trim() || 'Untitled chapter'
  return (
    <section className="space-y-2 rounded-2xl border border-border bg-panel p-1.5" aria-label={`Chapter ${info.index + 1} of ${count}`}>
      <div className="flex items-center">
        <button className="flex min-w-0 flex-1 items-start gap-2 rounded-xl px-3 py-2.5 text-left active:bg-hover" aria-expanded={expanded} onClick={onToggle}>
          {expanded ? <ChevronDown size={17} className="mt-0.5 shrink-0 text-faint" /> : <ChevronRight size={17} className="mt-0.5 shrink-0 text-faint" />}
          <span className="min-w-0 flex-1">
            <span className="block text-[16px] font-medium">
              {info.index + 1}. {title}
            </span>
            {chapter.act && <span className="block text-[12.5px] text-faint">{chapter.act}</span>}
            {chapter.summary && <span className={cn('mt-0.5 block text-[13.5px] text-muted', !expanded && 'line-clamp-2')}>{chapter.summary}</span>}
            <span className="mt-1.5 flex flex-wrap gap-1.5">
              <Badge tone={STATE_TONE[info.state]}>{STATE_LABELS[info.state]}</Badge>
              {info.pending && <Badge tone="accent">List waiting</Badge>}
              {info.redo && <Badge tone="accent">New version waiting</Badge>}
            </span>
            {scenes && <span className="mt-1 block text-[12.5px] text-faint">{`${sceneRangeLabel(scenes.range)}${scenes.own ? '' : ' (story default)'}`}</span>}
          </span>
        </button>
        <IconButton label={`Options for ${title}`} onClick={onMenu}>
          <Ellipsis size={18} />
        </IconButton>
      </div>
      {expanded && (
        <div className="space-y-0.5 px-1">
          {chapter.scenes.map((scene) => {
            const pov = povName(scene)
            const w = words[`manuscript/${scene.file}`] ?? 0
            const summary = loop ? list?.scenes[scene.id] : undefined
            const mark = loop ? stepMark(summary) : null
            const cont = continuityMark(summary)
            return (
              <div key={scene.id} id={`scene-${scene.id}`} className="rounded-xl">
                <div className="flex items-center">
                  <button className="min-w-0 flex-1 rounded-xl px-3 py-2 text-left active:bg-hover" onClick={() => onScene(scene.id)}>
                    <span className="block truncate text-[15px]">{scene.title}</span>
                    <span className="block truncate text-[12.5px] text-faint">{[pov, w > 0 ? counted(w, 'word') : null, scene.beats.trim() ? scene.beats.trim().replace(/\s+/g, ' ') : 'No beats yet'].filter(Boolean).join(' · ')}</span>
                    {mark && (
                      <span className="mt-1 flex flex-wrap gap-1.5">
                        <Badge tone={mark.tone}>{mark.label}</Badge>
                        {cont && <Badge tone={cont.tone}>{cont.label}</Badge>}
                      </span>
                    )}
                    {loop && (summary?.writtenBefore ?? []).map((b) => (
                      <span key={b.sceneId + b.label} className="mt-1 block text-[12.5px] text-warn">
                        {b.label}
                      </span>
                    ))}
                  </button>
                  {loop && (
                    <Button size="sm" variant="outline" onClick={() => onWrite(scene.id)}>
                      {summary && summary.step !== 'none' ? 'Open' : 'Write'}
                    </Button>
                  )}
                  <IconButton label={`Options for ${scene.title}`} onClick={() => onSceneMenu(scene.id)}>
                    <Ellipsis size={18} />
                  </IconButton>
                </div>
                {loop && summary?.changedSinceApproval && (
                  <div className="px-3 pb-1.5">
                    <Button size="sm" variant="ghost" onClick={() => onEditor(scene.id)}>
                      Open on the Write tab
                    </Button>
                  </div>
                )}
              </div>
            )
          })}
          <div className="pt-0.5 pb-1">
            <Button size="sm" variant="ghost" onClick={onAddScene}>
              <ListPlus size={15} /> Add scene
            </Button>
          </div>
        </div>
      )}
      {info.redo && (
        <div className="px-1">
          <RedoCard proposal={info.redo} info={info} />
        </div>
      )}
      {info.pending && (
        <div className="px-1 pb-1">
          <ScenesProposalCard proposal={info.pending} info={info} />
        </div>
      )}
    </section>
  )
}
