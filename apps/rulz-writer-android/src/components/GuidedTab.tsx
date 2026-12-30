import { Check, ChevronRight, Circle, ListPlus, Plus, Sparkles, Square, Wand2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import type { GuidedJob, GuidedLength, GuidedPlanning, GuidedSizeKey, GuidedTemplateId } from '@shared/guided'
import { GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE, GUIDED_PHONE_UPDATE_MESSAGE, GUIDED_SIZE_KEYS, GUIDED_SIZE_LABELS, GUIDED_SIZE_LIMITS, guidedChecklist, type GuidedChecklistItem } from '@shared/guided'
import { GUIDED_TEMPLATES, type GuidedEndingChoice, type GuidedField } from '@shared/guidedTemplates'
import { emptyFieldIds, endingParts, endingSuggestion, endingValue, isFormDirty, LONG_SCENE_NOTE, longScenes, sceneProblem, sceneShown, sizeShown } from '../lib/guidedForm'
import { lengthDefaults } from '@shared/guidedPlan'
import { cn } from '../lib/format'
import { isJobRunning, suggestionsJob, useGuided } from '../stores/guided'
import { checklistCaption, PLAN_UPDATE_MESSAGE } from '../lib/guidedPlan'
import { useGuidedPlan } from '../stores/guidedPlan'
import { useProject } from '../stores/project'
import { ActGuideScreen } from './guided/ActGuide'
import { CanonRulesScreen } from './guided/CanonRules'
import { ChapterGuideScreen } from './guided/ChapterGuide'
import { ModelsSection } from './guided/ModelsSection'
import { Header, Notice, Row } from './guided/parts'
import { ReadyScreen } from './guided/ReadyToWrite'
import { SceneSheet } from './guided/SceneSheet'
import { Badge, Button, Input, Select, Sheet, Spinner, Textarea } from './ui'

const PLURAL: Record<GuidedTemplateId, string> = {
  overview: 'Story overview',
  style: 'Writing style',
  character: 'Characters',
  place: 'Places',
  world: 'World and rules',
  group: 'Groups',
  item: 'Important items'
}
const SINGULAR: Record<GuidedTemplateId, string> = {
  overview: 'story overview',
  style: 'writing style',
  character: 'character',
  place: 'place',
  world: 'world entry',
  group: 'group',
  item: 'important item'
}
const CAN_SUGGEST: GuidedTemplateId[] = ['character', 'place', 'group', 'item']
const ENDING_LABELS: Record<GuidedEndingChoice, string> = { known: 'I know the ending', suggest: 'Let the AI suggest one', later: 'Decide later' }
const LENGTH_LABELS: Record<GuidedLength, string> = { short: 'Short story', novella: 'Novella', novel: 'Novel' }
const PLANNING_LABELS: Record<GuidedPlanning, string> = { chapters: 'Chapters first, scenes one chapter at a time', full: 'Plan everything up front' }

function statusLine(job: GuidedJob): string {
  if (job.status === 'queued') return 'Waiting for the computer…'
  if (job.status === 'waiting') return 'Waiting for the model…'
  return 'Writing…'
}

/** The Guided tab: the story setup checklist and the wizards (design: docs/guided-writing-design.md, section 8). */
export function GuidedTab() {
  const state = useProject((s) => s.state)
  const folder = state?.folder
  // (Field by field: the store also holds the open form, which changes at every key typed in it.)
  const g = {
    unsupported: useGuided((s) => s.unsupported),
    loaded: useGuided((s) => s.loaded),
    error: useGuided((s) => s.error),
    damaged: useGuided((s) => s.damaged),
    story: useGuided((s) => s.story),
    screen: useGuided((s) => s.screen),
    listTemplate: useGuided((s) => s.listTemplate),
    refresh: useGuided((s) => s.refresh),
    makeGuided: useGuided((s) => s.makeGuided)
  }
  const bibleKey = state ? state.bible.map((e) => e.id).join('|') : ''

  useEffect(() => {
    if (folder) void useGuided.getState().load(folder)
    // The bible ids: a new entry (made here or on the computer) changes which wizard lists it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [folder, bibleKey])

  if (!state) return null
  const body = (() => {
    if (g.unsupported) return <Notice>{GUIDED_PHONE_UPDATE_MESSAGE}</Notice>
    if (!g.loaded) return <div className="flex h-full items-center justify-center text-sm text-faint">Loading…</div>
    if (g.error) {
      return (
        <Notice>
          <p>{g.error}</p>
          <Button className="mt-3" onClick={() => void g.refresh()}>
            Try again
          </Button>
        </Notice>
      )
    }
    if (g.damaged) {
      return (
        <Notice>
          <p>{g.damaged}</p>
          <p className="mt-2 text-faint">Guided writing is off for this project until the file is fixed on the computer. The other tabs keep working.</p>
        </Notice>
      )
    }
    if (!g.story) {
      return (
        <Notice>
          <p className="text-[15px] text-text">This project is not a guided story yet.</p>
          <p className="mt-1">Guided writing sets up the story step by step: overview, style, characters and places. Your files stay as they are.</p>
          <Button variant="primary" className="mt-4 w-full" onClick={() => void g.makeGuided()}>
            Make this a guided story
          </Button>
        </Notice>
      )
    }
    if (g.screen === 'form') return <FormScreen />
    if (g.screen === 'list' && g.listTemplate) return <ListScreen template={g.listTemplate} />
    if (g.screen === 'guide') return <ChapterGuideScreen />
    if (g.screen === 'ready') return <ReadyScreen />
    if (g.screen === 'canon') return <CanonRulesScreen />
    if (g.screen === 'acts') return <ActGuideScreen />
    return <ChecklistScreen />
  })()

  return (
    <div className="h-full">
      {body}
      <AssistSheet />
      {/* S3: the scene loop opens as a sheet over any screen of the tab (Ready to write, the chapter guide). */}
      {g.story && <SceneSheet />}
    </div>
  )
}

// ---------------------------------------------------------------------------------------------
// Checklist
// ---------------------------------------------------------------------------------------------

function ChecklistScreen() {
  const state = useProject((s) => s.state)!
  const story = useGuided((s) => s.story)
  const docs = useGuided((s) => s.docs)
  const openOverview = useGuided((s) => s.openOverview)
  const openStyle = useGuided((s) => s.openStyle)
  const showList = useGuided((s) => s.showList)
  const openEntry = useGuided((s) => s.openEntry)
  const showGuide = useGuided((s) => s.showGuide)
  const showReady = useGuided((s) => s.showReady)
  const showCanon = useGuided((s) => s.showCanon)
  const showActs = useGuided((s) => s.showActs)
  const plan = useGuidedPlan((s) => s.plan)
  // 0.59.0: the Canon rules and Act guide items exist only when the computer sends `actsCanon`.
  const actsCanon = useGuidedPlan((s) => s.actsCanon)
  const planSupported = useGuidedPlan((s) => s.supported)
  const [other, setOther] = useState<string | null>(null)
  const list = useMemo(() => guidedChecklist(state, docs, story, plan, actsCanon), [state, docs, story, plan, actsCanon])
  const nameOf = (id: string): string => state.bible.find((e) => e.id === id)?.name ?? id

  const open = (item: GuidedChecklistItem): void => {
    if (item.id === 'overview') void openOverview()
    else if (item.id === 'style') void openStyle()
    else if (item.id === 'canonRules') showCanon()
    else if (item.id === 'actGuide') showActs()
    else if (item.id === 'chapterGuide') showGuide()
    else if (item.id === 'write') showReady()
    else if (item.template) showList(item.template)
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
        <p className="text-[14px] text-muted">Set up the story step by step. Each step is a form over a normal file, so you can still edit it in the Bible tab.</p>
        <section className="rounded-2xl border border-border bg-panel p-1.5">
          {list.items.map((item) => {
            const checked = item.status === 'done' || item.status === 'ready'
            return (
              <button key={item.id} className="flex min-h-14 w-full items-center gap-3 rounded-xl px-3 py-2 text-left active:bg-hover" onClick={() => open(item)}>
                <span className={cn('flex size-6 shrink-0 items-center justify-center rounded-full', checked ? 'bg-ok/15 text-ok' : 'text-faint')}>
                  {checked ? <Check size={15} /> : <Circle size={15} />}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block text-[15px] font-medium">{item.label}</span>
                  {checklistCaption(item) && <span className="block text-[12.5px] text-faint">{checklistCaption(item)}</span>}
                </span>
                {item.status === 'optional' && <Badge>Optional</Badge>}
                {item.status === 'ready' && <Badge tone="ok">Ready</Badge>}
                <ChevronRight size={18} className="text-faint" />
              </button>
            )
          })}
        </section>
        {/* Where Canon rules and the Act guide would be: an older computer says to update. */}
        {!actsCanon && planSupported && <p className="px-1 text-[12.5px] text-faint">{GUIDED_ACTS_CANON_UNSUPPORTED_MESSAGE}</p>}
        {list.otherEntries.length > 0 && (
          <section className="rounded-2xl border border-border bg-panel p-1.5">
            <h2 className="px-3 pt-2 pb-1 text-[13px] font-medium tracking-wide text-faint uppercase">Other entries</h2>
            {list.otherEntries.map((id) => (
              <button key={id} className="flex min-h-11 w-full items-center gap-2 rounded-xl px-3 py-2 text-left active:bg-hover" onClick={() => setOther(id)}>
                <span className="min-w-0 flex-1 truncate text-[15px]">{nameOf(id)}</span>
                <ChevronRight size={18} className="text-faint" />
              </button>
            ))}
          </section>
        )}
      </div>
      <Sheet open={other !== null} onOpenChange={(o) => !o && setOther(null)} title={other ? `Open ${nameOf(other)} in` : ''} description="Choose the form for this entry. It is added to the file when you save.">
        <div className="space-y-2 px-4 pb-4">
          {(['world', 'group', 'item'] as const).map((t) => (
            <Button
              key={t}
              className="w-full"
              onClick={() => {
                const id = other
                setOther(null)
                if (id) void openEntry(id, t)
              }}
            >
              {PLURAL[t]}
            </Button>
          ))}
        </div>
      </Sheet>
    </div>
  )
}

// ---------------------------------------------------------------------------------------------
// One wizard's entries
// ---------------------------------------------------------------------------------------------

function ListScreen({ template }: { template: GuidedTemplateId }) {
  const state = useProject((s) => s.state)!
  const story = useGuided((s) => s.story)
  const docs = useGuided((s) => s.docs)
  const closeList = useGuided((s) => s.closeList)
  const openEntry = useGuided((s) => s.openEntry)
  const openNew = useGuided((s) => s.openNew)
  const suggestFor = useGuided((s) => s.suggestFor)
  const running = useGuided((s) => isAnyRunning(s.jobs, s.ownJobs))
  const suggested = useGuided((s) => suggestionsJob(s, template) !== null)
  const showSuggestions = useGuided((s) => s.showSuggestions)
  const list = useMemo(() => guidedChecklist(state, docs, story), [state, docs, story])
  const item = list.items.find((i) => i.template === template)
  return (
    <div className="flex h-full flex-col">
      <Header title={PLURAL[template]} onBack={closeList} />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
          {(item?.entryIds.length ?? 0) === 0 ? (
            <p className="py-6 text-center text-[14px] text-faint">Nothing here yet.</p>
          ) : (
            <section className="rounded-2xl border border-border bg-panel p-1.5">
              {item!.entryIds.map((id) => (
                <button key={id} className="flex min-h-12 w-full items-center gap-2 rounded-xl px-3 py-2 text-left active:bg-hover" onClick={() => void openEntry(id, template)}>
                  <span className="min-w-0 flex-1 truncate text-[15px] font-medium">{state.bible.find((e) => e.id === id)?.name ?? id}</span>
                  <ChevronRight size={18} className="text-faint" />
                </button>
              ))}
            </section>
          )}
        </div>
      </div>
      <div className="space-y-2 border-t border-border px-4 py-3">
        <Button variant="primary" className="w-full" onClick={() => openNew(template)}>
          <Plus size={17} /> New {SINGULAR[template]}
        </Button>
        {suggested && (
          <Button className="w-full" onClick={() => showSuggestions(template)}>
            Show the suggestions
          </Button>
        )}
        {CAN_SUGGEST.includes(template) && (
          <Button className="w-full" disabled={running} onClick={() => void suggestFor(template)}>
            <Sparkles size={17} /> Suggest {PLURAL[template].toLowerCase()}
          </Button>
        )}
      </div>
    </div>
  )
}

function isAnyRunning(jobs: Record<string, GuidedJob>, own: string[]): boolean {
  return own.some((id) => jobs[id] && isJobRunning(jobs[id]))
}

// ---------------------------------------------------------------------------------------------
// The wizard form
// ---------------------------------------------------------------------------------------------

function FormScreen() {
  const form = useGuided((s) => s.form)
  const loading = useGuided((s) => s.formLoading)
  const saving = useGuided((s) => s.saving)
  const error = useGuided((s) => s.formError)
  const running = useGuided((s) => isAnyRunning(s.jobs, s.ownJobs))
  const closeForm = useGuided((s) => s.closeForm)
  const save = useGuided((s) => s.save)
  const setAssistOpen = useGuided((s) => s.setAssistOpen)
  const setName = useGuided((s) => s.setName)
  const [leaving, setLeaving] = useState(false)
  const focusField = useGuided((s) => s.focusField)
  const clearFocus = useGuided((s) => s.clearFocus)
  // Fix it on a field: scroll to it once the form is shown.
  useEffect(() => {
    if (!focusField || loading || !form) return
    document.getElementById(`field-${focusField}`)?.scrollIntoView({ block: 'center' })
    clearFocus()
  }, [focusField, loading, form, clearFocus])
  if (loading || !form) return <div className="flex h-full items-center justify-center text-sm text-faint">Loading…</div>
  const tpl = GUIDED_TEMPLATES[form.template]
  const dirty = isFormDirty(form)
  const named = form.template !== 'overview' && form.template !== 'style'
  const back = (): void => (dirty ? setLeaving(true) : closeForm())

  return (
    <div className="flex h-full flex-col">
      <Header title={tpl.label} onBack={back} />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-5 px-4 py-4">
          {form.readOnly && <p className="text-[14px] text-danger">This file is not valid UTF-8, so it can only be read here.</p>}
          {named && (
            <Row label="Name" hint="Shown in the Bible tab and used to find it in the story.">
              <Input value={form.name} disabled={form.readOnly} onChange={(e) => setName(e.target.value)} />
            </Row>
          )}
          {form.template === 'overview' && <OverviewTop />}
          {tpl.fields.map((f) => (
            <FieldRow key={f.id} field={f} />
          ))}
          {form.template === 'overview' && <OverviewBottom />}
          {form.extra.length > 0 && (
            <section className="space-y-2 rounded-2xl border border-border bg-panel p-3">
              <h2 className="text-[13px] font-medium tracking-wide text-faint uppercase">Other sections in this file</h2>
              <p className="text-[12.5px] text-faint">Edit these in the Bible tab.</p>
              {form.extra.map((b, i) => (
                <div key={i}>
                  <div className="text-[14px] font-medium">{b.heading}</div>
                  <p className="line-clamp-3 text-[13.5px] whitespace-pre-wrap text-muted">{b.text}</p>
                </div>
              ))}
            </section>
          )}
          {error && <p className="text-[14px] text-danger">{error}</p>}
        </div>
      </div>
      <div className="space-y-2 border-t border-border px-4 py-3">
        <Button variant="primary" className="w-full" disabled={saving || form.readOnly || (!dirty && form.target.kind !== 'new')} onClick={() => void save()}>
          {saving && <Spinner />} Save
        </Button>
        <Button className="w-full" disabled={form.readOnly} onClick={() => setAssistOpen(true)}>
          {running ? <Spinner /> : <Wand2 size={17} />} AI help
        </Button>
      </div>
      <ConflictSheet />
      <Sheet
        open={leaving}
        onOpenChange={setLeaving}
        title="Discard your changes?"
        description="This form has changes that are not saved."
        footer={
          <>
            <Button onClick={() => setLeaving(false)}>Keep editing</Button>
            <Button
              variant="danger"
              onClick={() => {
                setLeaving(false)
                closeForm()
              }}
            >
              Discard
            </Button>
          </>
        }
      />
    </div>
  )
}

function ConflictSheet() {
  const conflict = useGuided((s) => s.conflict)
  const form = useGuided((s) => s.form)
  const keepMine = useGuided((s) => s.keepMine)
  const useDisk = useGuided((s) => s.useDisk)
  // A new entry whose file the computer cannot name has nothing to put the changes on: only Close is offered.
  const canKeep = !(form?.target.kind === 'new' && !conflict?.entryId)
  return (
    <Sheet
      open={conflict !== null}
      onOpenChange={() => undefined}
      dismissable={false}
      title="Changed on another screen"
      description="This file was changed on the computer (or another phone) after you opened it."
      footer={
        <>
          <Button onClick={useDisk}>{canKeep ? 'Use the computer’s version' : 'Close'}</Button>
          {canKeep && (
            <Button variant="primary" onClick={keepMine}>
              Keep my changes
            </Button>
          )}
        </>
      }
    >
      <p className="px-4 pb-4 text-[14px] text-muted">Keeping your changes puts the fields you edited onto the computer’s version. Using the computer’s version drops them.</p>
    </Sheet>
  )
}

function SuggestionChip({ text, onUse }: { text: string; onUse: () => void }) {
  return (
    <div className="flex items-start gap-2 rounded-xl border border-dashed border-border-strong bg-panel-2 p-2.5">
      <p className="min-w-0 flex-1 py-1.5 text-[14px] whitespace-pre-wrap text-muted">{text}</p>
      <Button variant="outline" onClick={onUse}>
        Use
      </Button>
    </div>
  )
}

function FieldRow({ field }: { field: GuidedField }) {
  const form = useGuided((s) => s.form)!
  const setValue = useGuided((s) => s.setValue)
  const job = useGuided((s) => (s.shownJobId ? s.jobs[s.shownJobId] : undefined))
  const jobForm = useGuided((s) => (s.shownJobId ? s.jobForms[s.shownJobId] : undefined))
  const used = useGuided((s) => s.used)
  const use = useGuided((s) => s.use)
  const assist = useGuided((s) => s.assist)
  const running = useGuided((s) => isAnyRunning(s.jobs, s.ownJobs))
  const value = form.values[field.id] ?? ''
  const chips: { key: string; text: string }[] = []
  if (job && job.status === 'done' && job.result && jobForm === form.key) {
    if ('values' in job.result) {
      const v = job.result.values[field.id]
      if (v && v.trim() && !used.includes(`${job.id}:${field.id}`)) chips.push({ key: field.id, text: v })
    } else if ('options' in job.result && job.fieldId === field.id && !used.includes(`${job.id}:${field.id}`)) {
      job.result.options.forEach((text, i) => chips.push({ key: i === 0 ? field.id : `${field.id}:${i}`, text }))
    }
  }
  const useChip = (text: string): void => {
    if (!job) return
    // A used option hides all of its siblings (they were for the same field); a value suggestion only itself.
    use(job.id, field.id, field.id, field.id === 'ending' && form.template === 'overview' ? endingSuggestion(value, text) : text)
  }
  const ending = form.template === 'overview' && field.id === 'ending'
  const shown = ending ? endingParts(value).text : value

  return (
    <div id={`field-${field.id}`} className="space-y-1.5">
      <div>
        <div className="text-[15px] font-medium">{field.label}</div>
        <div className="text-[12px] text-faint">{field.hint}</div>
      </div>
      {ending && (
        <Select
          aria-label="How it ends"
          value={endingParts(value).choice ?? ''}
          disabled={form.readOnly}
          onChange={(e) => setValue(field.id, endingValue((e.target.value || null) as GuidedEndingChoice | null, endingParts(value).text))}
        >
          <option value="">How it ends: not chosen</option>
          {(Object.keys(ENDING_LABELS) as GuidedEndingChoice[]).map((c) => (
            <option key={c} value={c}>
              {ENDING_LABELS[c]}
            </option>
          ))}
        </Select>
      )}
      {field.size === 'line' ? (
        <Input aria-label={field.label} value={shown} disabled={form.readOnly} onChange={(e) => setValue(field.id, e.target.value)} />
      ) : (
        <Textarea
          aria-label={field.label}
          rows={field.id === 'summary' ? 4 : 3}
          value={shown}
          disabled={form.readOnly}
          onChange={(e) => setValue(field.id, ending ? endingValue(endingParts(value).choice, e.target.value) : e.target.value)}
        />
      )}
      {chips.map((c) => (
        <SuggestionChip key={c.key} text={c.text} onUse={() => useChip(c.text)} />
      ))}
      {field.id !== 'summary' && (
        <Button variant="ghost" disabled={running || form.readOnly} onClick={() => void assist('options', { fieldId: field.id })}>
          <ListPlus size={16} /> Options
        </Button>
      )}
    </div>
  )
}

function OverviewTop() {
  const form = useGuided((s) => s.form)!
  const setProject = useGuided((s) => s.setProject)
  return (
    <Row label="Title" hint="The story’s title.">
      <Input value={form.project.title} disabled={form.readOnly} onChange={(e) => setProject({ title: e.target.value })} />
    </Row>
  )
}

function OverviewBottom() {
  const form = useGuided((s) => s.form)!
  const setProject = useGuided((s) => s.setProject)
  const setSetup = useGuided((s) => s.setSetup)
  const planSupported = useGuidedPlan((s) => s.supported)
  const setLength = useGuided((s) => s.setLength)
  const setSize = useGuided((s) => s.setSize)
  const defaultSize = useGuided((s) => s.useDefaultSize)
  const setScene = useGuided((s) => s.setScene)
  const defaultScenes = useGuided((s) => s.useDefaultScenes)
  return (
    <>
      {form.setup && (
        <>
          <Row label="Story length" hint="How long the finished story should be.">
            <Select value={form.setup.length} onChange={(e) => setLength(e.target.value as GuidedLength)}>
              {(Object.keys(LENGTH_LABELS) as GuidedLength[]).map((v) => (
                <option key={v} value={v}>
                  {LENGTH_LABELS[v]}
                </option>
              ))}
            </Select>
            {!planSupported && <p className="text-[12px] text-faint">{PLAN_UPDATE_MESSAGE}</p>}
            {planSupported && <p className="text-[12px] text-faint">Picking a length fills in the three numbers below. You can change any of them.</p>}
            {(planSupported ? GUIDED_SIZE_KEYS : []).map((key: GuidedSizeKey) =>
              key === 'scenesPerChapter' && form.sceneRanges ? (
                <div key={key} className="space-y-1">
                  <div className="flex items-center gap-2">
                    <label className="min-w-0 flex-1 text-[14px]" htmlFor="size-scenes-from">
                      {GUIDED_SIZE_LABELS[key]}
                      <span className="block text-[12px] text-faint">
                        {GUIDED_SIZE_LIMITS[key][0]} to {GUIDED_SIZE_LIMITS[key][1]}. Leave both empty for the story length’s number. One number means exactly that many.
                      </span>
                    </label>
                  </div>
                  <div className="flex items-center gap-2">
                    <label className="text-[12.5px] text-faint" htmlFor="size-scenes-from">
                      From
                    </label>
                    <Input
                      id="size-scenes-from"
                      className="w-20 text-right"
                      type="text"
                      inputMode="numeric"
                      placeholder={String(lengthDefaults(form.setup!.length).sceneRange.min)}
                      value={sceneShown(form).from}
                      onChange={(e) => setScene('from', e.target.value)}
                    />
                    <label className="text-[12.5px] text-faint" htmlFor="size-scenes-to">
                      To
                    </label>
                    <Input
                      id="size-scenes-to"
                      className="w-20 text-right"
                      type="text"
                      inputMode="numeric"
                      placeholder={String(lengthDefaults(form.setup!.length).sceneRange.max)}
                      value={sceneShown(form).to}
                      onChange={(e) => setScene('to', e.target.value)}
                    />
                    {form.setup!.sceneRange !== null && (
                      <Button size="sm" variant="ghost" onClick={defaultScenes}>
                        Use default
                      </Button>
                    )}
                  </div>
                  {sceneProblem(form) && <p className="text-[12.5px] text-warn">{sceneProblem(form)}</p>}
                </div>
              ) : (
              <div key={key} className="flex items-center gap-2">
                <label className="min-w-0 flex-1 text-[14px]" htmlFor={`size-${key}`}>
                  {GUIDED_SIZE_LABELS[key]}
                  <span className="block text-[12px] text-faint">
                    {GUIDED_SIZE_LIMITS[key][0].toLocaleString('en-US')} to {GUIDED_SIZE_LIMITS[key][1].toLocaleString('en-US')}
                  </span>
                </label>
                <Input id={`size-${key}`} className="w-28 text-right" type="text" inputMode="numeric" value={sizeShown(form, key)} onChange={(e) => setSize(key, e.target.value)} />
                {form.setup![key] !== null && (
                  <Button size="sm" variant="ghost" onClick={() => defaultSize(key)}>
                    Use default
                  </Button>
                )}
              </div>
              )
            )}
            {!form.sceneRanges && planSupported && <p className="text-[12px] text-faint">{GUIDED_PHONE_UPDATE_MESSAGE}</p>}
            {longScenes(form) && <p className="text-[12.5px] text-warn">{LONG_SCENE_NOTE}</p>}
          </Row>
          <Row label="Planning style" hint="Can be changed until the first scene is written.">
            <Select value={form.setup.planning} onChange={(e) => setSetup({ planning: e.target.value as GuidedPlanning })}>
              {(Object.keys(PLANNING_LABELS) as GuidedPlanning[]).map((v) => (
                <option key={v} value={v}>
                  {PLANNING_LABELS[v]}
                </option>
              ))}
            </Select>
          </Row>
          <ModelsSection />
        </>
      )}
      <Row label="Point of view and tense" hint="For example close third person, past tense.">
        <Input value={form.project.povTense} onChange={(e) => setProject({ povTense: e.target.value })} />
      </Row>
    </>
  )
}

// ---------------------------------------------------------------------------------------------
// AI help sheet
// ---------------------------------------------------------------------------------------------

function AssistSheet() {
  const open = useGuided((s) => s.assistOpen)
  const setOpen = useGuided((s) => s.setAssistOpen)
  const form = useGuided((s) => s.form)
  const screen = useGuided((s) => s.screen)
  const shown = useGuided((s) => (s.shownJobId ? s.jobs[s.shownJobId] : undefined))
  const shownForm = useGuided((s) => (s.shownJobId ? s.jobForms[s.shownJobId] : undefined))
  const running = useGuided((s) => isAnyRunning(s.jobs, s.ownJobs))
  const assist = useGuided((s) => s.assist)
  const abort = useGuided((s) => s.abort)
  const retry = useGuided((s) => s.retry)
  const useAll = useGuided((s) => s.useAll)
  const [pasted, setPasted] = useState('')
  const inForm = screen === 'form' && form !== null
  const job = shown && (isJobRunning(shown) || shownForm === (inForm ? form!.key : null)) ? shown : undefined
  const empty = form ? emptyFieldIds(form.template, form.values).length : 0

  return (
    <Sheet open={open} onOpenChange={setOpen} title="AI help" description="The computer writes suggestions. Nothing is saved until you press Use and then Save.">
      <div className="space-y-3 px-4 pb-4">
        {inForm && (
          <div className="space-y-2">
            <Button className="w-full" disabled={running || empty === 0} onClick={() => void assist('fill')}>
              <Sparkles size={17} /> Fill empty fields
            </Button>
            <Button className="w-full" disabled={running || empty === 0} onClick={() => void assist('interview')}>
              Interview me
            </Button>
            {form!.template === 'style' && (
              <>
                <Button className="w-full" disabled={running} onClick={() => void assist('sample')}>
                  Show me a sample
                </Button>
                <Textarea aria-label="A page of writing you like" rows={4} placeholder="Paste a page of writing you like" value={pasted} onChange={(e) => setPasted(e.target.value)} />
                <Button className="w-full" disabled={running || pasted.trim() === ''} onClick={() => void assist('describeStyle', { pasted })}>
                  Describe my style
                </Button>
              </>
            )}
            {empty === 0 && <p className="text-[12.5px] text-faint">Every field already has text, so Fill and Interview have nothing to do.</p>}
          </div>
        )}
        {job && (
          <section className="space-y-3 rounded-2xl border border-border bg-panel-2 p-3">
            {isJobRunning(job) && (
              <div className="flex items-center gap-2">
                <Spinner className="text-accent" />
                <div className="min-w-0 flex-1 text-[14px] font-medium">{statusLine(job)}</div>
                <Button size="sm" onClick={() => void abort()}>
                  <Square size={13} /> Stop
                </Button>
              </div>
            )}
            {job.status === 'stopped' && <p className="text-[14px] text-muted">Stopped.</p>}
            {job.status === 'error' && (
              <div className="space-y-2">
                <p className="text-[14px] text-danger-text">{job.error ?? 'The AI help did not work.'}</p>
                <Button disabled={running} onClick={() => void retry()}>
                  Retry
                </Button>
              </div>
            )}
            {job.status === 'done' && job.result && <JobResult job={job} onUseAll={useAll} />}
          </section>
        )}
      </div>
    </Sheet>
  )
}

function JobResult({ job, onUseAll }: { job: GuidedJob; onUseAll: () => void }) {
  const used = useGuided((s) => s.used)
  const answers = useGuided((s) => s.answers)
  const setAnswer = useGuided((s) => s.setAnswer)
  const fillFromAnswers = useGuided((s) => s.fillFromAnswers)
  const useCard = useGuided((s) => s.useCard)
  const running = useGuided((s) => isAnyRunning(s.jobs, s.ownJobs))
  const result = job.result!
  if ('values' in result) {
    const n = Object.entries(result.values).filter(([id, v]) => v.trim() && !used.includes(`${job.id}:${id}`)).length
    return (
      <div className="space-y-2">
        <p className="text-[14px] text-muted">{n === 0 ? 'All suggestions were used.' : `${n} suggestion${n === 1 ? ' is' : 's are'} shown under the fields.`}</p>
        {n > 0 && (
          <Button className="w-full" onClick={onUseAll}>
            Use all
          </Button>
        )}
      </div>
    )
  }
  if ('options' in result) return <p className="text-[14px] text-muted">The options are shown under the field.</p>
  if ('text' in result) return <p className="text-[14px] leading-relaxed whitespace-pre-wrap text-body">{result.text}</p>
  if ('cards' in result) {
    return (
      <div className="space-y-2">
        {result.cards.length === 0 && <p className="text-[14px] text-muted">No new ideas this time.</p>}
        {result.cards.map((c) => (
          <div key={c.name} className="flex items-start gap-2 rounded-xl border border-dashed border-border-strong bg-panel p-2.5">
            <div className="min-w-0 flex-1 py-1">
              <div className="text-[15px] font-medium">{c.name}</div>
              <p className="text-[13.5px] text-muted">{c.line}</p>
            </div>
            <Button variant="outline" disabled={used.includes(`${job.id}:card:${c.name}`)} onClick={() => useCard(job.id, c.name, c.line)}>
              Use
            </Button>
          </div>
        ))}
      </div>
    )
  }
  // interview
  return (
    <div className="space-y-3">
      {result.questions.map((q, i) => (
        <div key={i} className="space-y-1.5">
          <div className="text-[14.5px] font-medium">{q.question}</div>
          {q.suggestion && answers[i] !== q.suggestion && <SuggestionChip text={q.suggestion} onUse={() => setAnswer(i, q.suggestion)} />}
          <Textarea aria-label={q.question} rows={2} value={answers[i] ?? ''} onChange={(e) => setAnswer(i, e.target.value)} />
        </div>
      ))}
      <Button className="w-full" disabled={running || answers.every((a) => a.trim() === '')} onClick={() => void fillFromAnswers()}>
        Fill from my answers
      </Button>
    </div>
  )
}
