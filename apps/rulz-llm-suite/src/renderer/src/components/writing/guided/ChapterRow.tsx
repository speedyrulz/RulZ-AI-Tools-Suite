import { ArrowDown, ArrowUp, ChevronRight, Ellipsis, Hash, Layers, ListTree, Pencil, Plus, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { actGuideOf } from '@shared/guidedPlan'
import type { NovelChapter, NovelScene } from '@shared/novel'
import { ACT_TEXT } from '../../../lib/guidedActsView'
import { cn, formatNumber } from '../../../lib/format'
import { chapterScenesLine, sceneWords, removeText, STATE_LABELS, type ChapterRowInfo } from '../../../lib/guidedPlanView'
import { isDrafted, sceneMark } from '../../../lib/guidedSceneView'
import { activeJobOf, activePlanJobOf, useGuided } from '../../../stores/guided'
import { useGuidedScene } from '../../../stores/guidedScene'
import { useGuidedPlan } from '../../../stores/guidedPlan'
import { useNovel } from '../../../stores/novel'
import { Badge, Button, DropdownMenu, Field, IconButton, NumberInput, Select, type MenuItem } from '../../ui'
import { ConfirmDialog, DraftArea, DraftInput, NameDialog, useChoiceCommit } from '../common'
import { ChapterActDialog } from './ChapterActDialog'
import { ChapterScenesDialog } from './ChapterScenesDialog'
import { RedoCard } from './RedoCard'
import { ScenesProposal } from './ScenesProposal'

/** One scene of an applied chapter: title, beats, point of view, who is present and the target length, edited in place. */
function SceneBlock({
  scene,
  chapter,
  index,
  words,
  open,
  onToggle,
  onRemove
}: {
  scene: NovelScene
  chapter: NovelChapter
  index: number
  words: number
  open: boolean
  onToggle: () => void
  onRemove: () => void
}) {
  const bible = useNovel((s) => s.state?.bible)
  const store = useNovel.getState()
  const characters = (bible ?? []).filter((e) => e.kind === 'character').sort((a, b) => a.name.localeCompare(b.name))
  const known = new Set((bible ?? []).map((e) => e.id))
  const povChoice = useChoiceCommit<string | null>(scene.pov, (mine, was) => useNovel.getState().setScene(scene.id, 'pov', mine, { was }))
  const presentChoice = useChoiceCommit<string[]>(scene.present, (mine, was) => useNovel.getState().setScene(scene.id, 'present', mine, { was }))
  const targetChoice = useChoiceCommit<number | null>(scene.targetWords, (mine, was) => useNovel.getState().setScene(scene.id, 'targetWords', mine, { was }))
  const last = chapter.scenes.length <= 1
  const summary = useGuidedScene((s) => s.list?.scenes[scene.id])
  const mark = sceneMark(summary)
  const move =(dir: -1 | 1): void => {
    void store.patch([{ op: 'moveScene', sceneId: scene.id, toChapterId: chapter.id, index: index + dir }])
  }
  const ref = useRef<HTMLLIElement>(null)
  const focus = useGuidedPlan((s) => s.focus)
  useEffect(() => {
    if (focus?.sceneId === scene.id) ref.current?.scrollIntoView({ block: 'nearest' })
  }, [focus, scene.id])
  return (
    <li ref={ref} id={`scene-${scene.id}`} className="rounded-lg border border-border bg-panel">
      <div className="flex items-center gap-1 px-2 py-1.5">
        <button type="button" className="flex min-w-0 flex-1 items-center gap-1.5 text-left text-[13px]" aria-expanded={open} aria-label={`${open ? 'Collapse' : 'Expand'} scene ${index + 1}`} onClick={onToggle}>
          <ChevronRight size={13} className={cn('shrink-0 text-faint transition-transform', open && 'rotate-90')} aria-hidden />
          <span className="shrink-0 text-xs text-faint tabular-nums">{index + 1}.</span>
          <span className="min-w-0 flex-1 truncate">{scene.title}</span>
          {words > 0 && <span className="shrink-0 text-[11px] text-faint tabular-nums">{formatNumber(words)} words</span>}
        </button>
        <Badge tone={mark.tone}>{mark.label}</Badge>
        <Button size="sm" variant="ghost" aria-label={`Open scene ${index + 1} in the scene loop`} onClick={() => useGuided.getState().openScene(scene.id)}>
          {summary?.started ? 'Open' : 'Start'}
        </Button>
        <IconButton size="sm" label="Move scene up" disabled={index === 0} onClick={() => move(-1)}>
          <ArrowUp size={14} />
        </IconButton>
        <IconButton size="sm" label="Move scene down" disabled={index === chapter.scenes.length - 1} onClick={() => move(1)}>
          <ArrowDown size={14} />
        </IconButton>
        <IconButton size="sm" label="Remove scene" disabled={last} title={last ? 'A chapter keeps at least one scene.' : undefined} onClick={onRemove}>
          <Trash2 size={14} />
        </IconButton>
      </div>
      {(summary?.writtenBefore ?? []).map((w) => (
        <p key={w.sceneId} className="px-3 pb-1.5 text-xs text-muted">
          {w.label}
        </p>
      ))}
      {open && (
        <div className="space-y-3 border-t border-border px-3 py-3">
          <Field label="Title">
            <DraftInput value={scene.title} onCommit={(v, was) => (v.trim() ? store.setScene(scene.id, 'title', v.trim(), { was }) : undefined)} />
          </Field>
          <Field label="Beats" hint="What happens, in a few lines">
            <DraftArea value={scene.beats} rows={4} placeholder="What happens in this scene." onCommit={(v, was) => store.setScene(scene.id, 'beats', v, { was })} />
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Point of view">
              <Select aria-label="Point of view" value={scene.pov ?? ''} onChange={(e) => void povChoice.run(e.target.value || null)}>
                <option value="">No one in particular</option>
                {scene.pov && !known.has(scene.pov) && <option value={scene.pov}>{scene.pov} (no such entry)</option>}
                {characters.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </Select>
              {povChoice.notice}
            </Field>
            <Field label="Target words">
              <NumberInput className="w-full" value={scene.targetWords} placeholder="None" min={0} step={100} onChange={(v) => void targetChoice.run(v === null || v <= 0 ? null : Math.round(v))} />
              {targetChoice.notice}
            </Field>
          </div>
          <Field label="Present" hint="Characters in the scene">
            {characters.length === 0 ? (
              <p className="text-xs text-faint">Add characters to the story bible to pick them here.</p>
            ) : (
              <div className="flex flex-wrap gap-x-4 gap-y-1">
                {characters.map((c) => (
                  <label key={c.id} className="flex items-center gap-2 text-[13px]">
                    <input type="checkbox" checked={scene.present.includes(c.id)} onChange={(e) => void presentChoice.run(e.target.checked ? [...scene.present, c.id] : scene.present.filter((id) => id !== c.id))} />
                    {c.name}
                  </label>
                ))}
              </div>
            )}
            {presentChoice.notice}
          </Field>
        </div>
      )}
    </li>
  )
}

type Removing = { kind: 'chapter' | 'scene'; id: string; label: string; words: number } | null

/** A chapter of the guide: title, act, state, its waiting plans, and (opened) its synopsis and scenes. */
export function ChapterRow({ info, total }: { info: ChapterRowInfo; total: number }) {
  const { chapter, index, state, words, pending, redo, lockedReason: planLock } = info
  const wordsMap = useNovel((s) => s.state?.words)
  // A chapter with a drafted scene keeps its plan: Redo and Plan scenes are off (S3 tells chapterPlanState what S2 could not).
  const drafted = useGuidedScene((s) => chapter.scenes.some((sc) => isDrafted(s.list?.scenes[sc.id])))
  const canRedo = info.canRedo && !drafted
  const canPlanScenes = info.canPlanScenes && !drafted
  const lockedReason = drafted && !planLock ? 'A scene of this chapter was drafted, so its plan is kept as it is.' : planLock
  const blocked = useNovel((s) => !!s.state?.blocked)
  const busy = useGuided((s) => activeJobOf(s.jobs, s.folder) !== null || activePlanJobOf(s.planJobs, s.folder) !== null)
  const planDamaged = useGuided((s) => !!s.planDamaged)
  const [open, setOpen] = useState(false)
  const [openScenes, setOpenScenes] = useState<Set<string>>(new Set())
  const [removing, setRemoving] = useState<Removing>(null)
  const [adding, setAdding] = useState(false)
  const [scenesForm, setScenesForm] = useState(false)
  const ref = useRef<HTMLLIElement>(null)
  const focus = useGuidedPlan((s) => s.focus)
  const store = useNovel.getState()
  const plans = useGuidedPlan.getState()
  const setup = useGuided((s) => s.story?.setup)
  const plan = useGuided((s) => s.plan)
  const scenesLine = chapterScenesLine(planDamaged ? null : plan, setup, chapter.id)
  const guide = useMemo(() => actGuideOf(plan), [plan])
  const [actForm, setActForm] = useState(false)

  // Fix it and Open can point at this chapter (or one of its scenes): open it and scroll it into view.
  useEffect(() => {
    if (!focus || focus.chapterId !== chapter.id) return
    setOpen(true)
    if (focus.sceneId) setOpenScenes((s) => new Set(s).add(focus.sceneId as string))
    ref.current?.scrollIntoView({ block: 'nearest' })
    useGuidedPlan.getState().clearFocus()
  }, [focus, chapter.id])

  const toggleScene = (id: string): void =>
    setOpenScenes((s) => {
      const n = new Set(s)
      if (n.has(id)) n.delete(id)
      else n.add(id)
      return n
    })
  const planOff = busy || planDamaged || blocked
  const items: (MenuItem | 'sep')[] = [
    { label: 'Move up', icon: <ArrowUp size={13} />, disabled: index === 0, onSelect: () => void store.patch([{ op: 'moveChapter', chapterId: chapter.id, index: index - 1 }]) },
    { label: 'Move down', icon: <ArrowDown size={13} />, disabled: index === total - 1, onSelect: () => void store.patch([{ op: 'moveChapter', chapterId: chapter.id, index: index + 1 }]) },
    ...(guide ? [{ label: ACT_TEXT.actMenu, takesFocus: true, icon: <Layers size={13} />, disabled: blocked, onSelect: () => setActForm(true) } satisfies MenuItem] : []),
    'sep',
    { label: 'Redo with a note…', takesFocus: true, icon: <Pencil size={13} />, disabled: !canRedo || planOff, onSelect: () => plans.openDialog({ kind: 'redo', chapterId: chapter.id }) },
    { label: state === 'planned' ? 'Plan scenes again…' : 'Plan scenes…', takesFocus: true, icon: <ListTree size={13} />, disabled: !canPlanScenes || planOff, onSelect: () => plans.openDialog({ kind: 'scenes', chapterId: chapter.id }) },
    { label: 'Scenes per chapter…', takesFocus: true, icon: <Hash size={13} />, disabled: !canPlanScenes || planDamaged, onSelect: () => setScenesForm(true) },
    { label: 'Add scene…', takesFocus: true, icon: <Plus size={13} />, disabled: blocked, onSelect: () => setAdding(true) },
    'sep',
    { label: 'Remove chapter…', takesFocus: true, icon: <Trash2 size={13} />, danger: true, onSelect: () => setRemoving({ kind: 'chapter', id: chapter.id, label: chapter.title, words }) }
  ]
  const tone = state === 'written' ? 'ok' : state === 'planned' ? 'accent' : 'neutral'
  return (
    <li ref={ref} id={`chapter-${chapter.id}`} className="space-y-2">
      <div className="rounded-xl border border-border bg-panel">
        <div className="flex items-center gap-2 px-3 py-2.5">
          <button type="button" className="flex min-w-0 flex-1 items-center gap-2 text-left" aria-expanded={open} aria-label={`${open ? 'Collapse' : 'Expand'} chapter ${index + 1}, ${chapter.title}`} onClick={() => setOpen((o) => !o)}>
            <ChevronRight size={14} className={cn('shrink-0 text-faint transition-transform', open && 'rotate-90')} aria-hidden />
            <span className="shrink-0 text-xs text-faint tabular-nums">{index + 1}.</span>
            <span className="min-w-0 truncate text-[13px] font-medium">{chapter.title}</span>
            {chapter.act && <span className="shrink-0 text-[11px] text-faint">{chapter.act}</span>}
          </button>
          {scenesLine && (
            <span className={cn('shrink-0 text-[11px] tabular-nums', scenesLine.own ? 'text-muted' : 'text-faint')} title={scenesLine.own ? "This chapter's own scene range" : "This chapter uses the story's scene range"}>
              {scenesLine.text}
            </span>
          )}
          {pending && <Badge tone="warn">List waiting</Badge>}
          <Badge tone={tone}>{STATE_LABELS[state]}</Badge>
          {words > 0 && <span className="shrink-0 text-[11px] text-faint tabular-nums">{formatNumber(words)} words</span>}
          <DropdownMenu
            trigger={
              <button className="rounded p-1 text-faint hover:bg-hover hover:text-text focus-visible:outline-2 focus-visible:outline-accent data-[state=open]:bg-hover" aria-label={`Options for ${chapter.title}`} disabled={blocked}>
                <Ellipsis size={14} />
              </button>
            }
            items={items}
          />
        </div>
        {!open && chapter.summary.trim() && <p className="line-clamp-2 border-t border-border px-3 py-2 text-xs text-faint">{chapter.summary}</p>}
        {open && (
          <div className="space-y-3 border-t border-border px-3 py-3">
            {lockedReason && <p className="text-xs text-faint">{lockedReason}</p>}
            <div className="grid grid-cols-2 gap-3">
              <Field label="Title">
                <DraftInput value={chapter.title} onCommit={(v, was) => (v.trim() ? store.setChapter(chapter.id, 'title', v.trim(), { was }) : undefined)} />
              </Field>
              <Field label="Act">
                <DraftInput value={chapter.act} placeholder="Act I" onCommit={(v, was) => store.setChapter(chapter.id, 'act', v.trim(), { was })} />
              </Field>
            </div>
            <Field label="Synopsis" hint="Two or three sentences">
              <DraftArea value={chapter.summary} rows={3} onCommit={(v, was) => (v === chapter.summary ? undefined : store.setChapter(chapter.id, 'summary', v, { was }))} />
            </Field>
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-xs font-semibold text-faint">Scenes</h3>
                <Button size="sm" variant="ghost" disabled={blocked} onClick={() => setAdding(true)}>
                  <Plus size={14} aria-hidden /> Add scene
                </Button>
              </div>
              {chapter.scenes.length === 0 ? (
                <p className="text-xs text-faint">No scenes yet.</p>
              ) : (
                <ul className="space-y-1.5">
                  {chapter.scenes.map((scene, si) => {
                    const w = wordsMap ? sceneWords(scene, wordsMap) : 0
                    return (
                      <SceneBlock
                        key={scene.id}
                        scene={scene}
                        chapter={chapter}
                        index={si}
                        words={w}
                        open={openScenes.has(scene.id)}
                        onToggle={() => toggleScene(scene.id)}
                        onRemove={() => setRemoving({ kind: 'scene', id: scene.id, label: scene.title, words: w })}
                      />
                    )
                  })}
                </ul>
              )}
            </div>
          </div>
        )}
      </div>
      {redo && <RedoCard proposal={redo} chapter={chapter} chapterNo={index + 1} />}
      {pending && <ScenesProposal proposal={pending} chapter={chapter} chapterNo={index + 1} />}
      {guide && <ChapterActDialog open={actForm} onOpenChange={setActForm} guide={guide} chapterId={chapter.id} chapterNo={index + 1} title={chapter.title} label={chapter.act} />}
      <ChapterScenesDialog open={scenesForm} onOpenChange={setScenesForm} chapterId={chapter.id} chapterNo={index + 1} title={chapter.title} />
      <NameDialog open={adding} onOpenChange={setAdding} title="Add scene" label="Title" confirm="Add" onSubmit={(title) => void store.addScene(chapter.id, title)} />
      <ConfirmDialog
        open={!!removing}
        onOpenChange={(o) => !o && setRemoving(null)}
        title={removing?.kind === 'chapter' ? 'Remove this chapter?' : 'Remove this scene?'}
        body={
          <>
            {removing && removeText(removing.kind, removing.label, removing.words).map((t, i) => <p key={i}>{t}</p>)}
          </>
        }
        confirm="Remove"
        onConfirm={() => {
          if (!removing) return
          if (removing.kind === 'scene') void store.deleteScene(removing.id)
          else void store.deleteChapter(removing.id)
        }}
      />
    </li>
  )
}
