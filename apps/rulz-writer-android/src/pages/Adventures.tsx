import { ArrowLeft, Pencil, Plus } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import type { Adventure, AdventureSetup, AdventureStarter } from '@shared/adventure'
import type { PhoneModel } from '@shared/phone'
import { ModelPicker } from '../components/ModelPicker'
import type { NovelProjectSummary } from '@shared/novel'
import { Badge, Button, Field, IconButton, Input, Select, Sheet, Switch, Textarea, TopBar } from '../components/ui'
import { relativeTime, counted } from '../lib/format'
import { link } from '../lib/remote'
import { adventureError, useAdventure } from '../stores/adventure'
import { changeNewAdventure, formHere, sendNewAdventure, takeStarter, typedOver, useNewAdventure } from '../stores/newAdventure'
import { useUi } from '../stores/ui'

type Model = PhoneModel

export function SetupFields({ setup, setSetup, models, full = false }: {
  setup: AdventureSetup
  setSetup: (setup: AdventureSetup) => void
  models: Model[]
  full?: boolean
}) {
  const change = (patch: Partial<AdventureSetup>): void => setSetup({ ...setup, ...patch })
  return (
    <div className="space-y-3">
      <Field label="Title">
        <Input aria-label="Title" value={setup.title} onChange={(e) => change({ title: e.target.value })} />
      </Field>
      <Field label="Genre">
        <Input aria-label="Genre" value={setup.genre} onChange={(e) => change({ genre: e.target.value })} />
      </Field>
      {full && (
        <>
          <Field label="Premise">
            <Textarea aria-label="Premise" rows={3} value={setup.premise} onChange={(e) => change({ premise: e.target.value })} />
          </Field>
          <Field label="Your character">
            <Textarea
              aria-label="Your character"
              rows={2}
              value={setup.character}
              onChange={(e) => change({ character: e.target.value })}
            />
          </Field>
        </>
      )}
      <Field label="Tone">
        <Input aria-label="Tone" value={setup.tone} onChange={(e) => change({ tone: e.target.value })} />
      </Field>
      <Field label="Passage length">
        <Select
          aria-label="Passage length"
          value={setup.length}
          onChange={(e) => change({ length: e.target.value as AdventureSetup['length'] })}
        >
          <option value="short">Short</option>
          <option value="medium">Medium</option>
          <option value="long">Long</option>
        </Select>
      </Field>
      <Field label="Choices">
        <Select aria-label="Choices" value={setup.choiceCount} onChange={(e) => change({ choiceCount: Number(e.target.value) })}>
          {[2, 3, 4].map((number) => <option key={number}>{number}</option>)}
        </Select>
      </Field>
      <Field label="Model">
        <ModelPicker models={models} value={setup.modelId} onChange={(modelId) => change({ modelId })} placeholder="Loaded model" />
      </Field>
      <Field label="Temperature" hint="Leave empty for the default.">
        <Input
          aria-label="Temperature"
          type="number"
          step="0.1"
          value={setup.temperature ?? ''}
          onChange={(e) => change({ temperature: e.target.value === '' ? null : Number(e.target.value) })}
        />
      </Field>
    </div>
  )
}

/** Opens an adventure from the list. It may answer late: the app goes to it only when the list is still on screen. */
export async function openFromList(id: string): Promise<void> {
  if (!(await useAdventure.getState().open(id))) return
  const ui = useUi.getState()
  if (ui.view === 'adventures') ui.go('adventure-play')
  else useAdventure.getState().close()
}

/** Shows an adventure that was just created. close() drops one still being opened, which would replace it. */
export function showCreated(adventure: Adventure): void {
  useAdventure.getState().close()
  useAdventure.setState({ adventure, position: adventure.currentId })
}

/** Creating may be answered late: the app goes to the new adventure only when the page it was made on is still open (`pageOpen`: not left and opened again). */
export function enterCreated(adventure: Adventure, pageOpen: boolean): boolean {
  const ui = useUi.getState()
  if (!pageOpen || ui.view !== 'adventure-new') {
    void useAdventure.getState().load()
    toast.info(`“${adventure.setup.title}” was created. It is in the list of adventures.`)
    return false
  }
  showCreated(adventure)
  ui.go('adventure-play')
  return true
}

export function Adventures() {
  const { list, error, load, update } = useAdventure()
  const go = useUi((s) => s.go)
  const [rename, setRename] = useState<string | null>(null)
  const [title, setTitle] = useState('')
  useEffect(() => { void load() }, [load])
  const saveName = (): void => {
    if (rename && title.trim()) void update(rename, { title: title.trim() }).then((ok) => ok && setRename(null))
  }
  // An adventure still being opened is given up when the list is left for anything but playing it.
  useEffect(() => () => { if (useUi.getState().view !== 'adventure-play') useAdventure.getState().close() }, [])
  return (
    <div className="flex h-full flex-col">
      <TopBar>
        <IconButton label="Back" onClick={() => go('projects')}><ArrowLeft size={20} /></IconButton>
        <h1 className="flex-1 text-[17px] font-semibold">Adventures</h1>
      </TopBar>
      <div className="px-safe pb-safe min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-3 px-4 py-4">
          <Button variant="primary" className="w-full" onClick={() => go('adventure-new')}>
            <Plus size={18} /> New adventure
          </Button>
          {error && <p className="text-danger">{error}</p>}
          {!error && !list.length && <p className="py-8 text-center text-faint">No adventures yet.</p>}
          {list.map((item) => (
            <div key={item.id} className="flex items-center rounded-2xl border border-border bg-panel">
              <button
                className="min-h-16 min-w-0 flex-1 p-4 text-left"
                onClick={() => void openFromList(item.id)}
              >
                <span className="block font-medium">{item.title} {item.ended && <Badge>Ended</Badge>}</span>
                <span className="block text-sm text-faint">
                  {item.genre} · {counted(item.nodeCount, 'passage')} · {relativeTime(item.updatedAt)}
                  {item.worldTitle ? ` · ${item.worldTitle}` : ''}
                </span>
              </button>
              <IconButton label={`Rename ${item.title}`} onClick={() => {
                setRename(item.id)
                setTitle(item.title)
              }}>
                <Pencil size={18} />
              </IconButton>
            </div>
          ))}
        </div>
      </div>
      <Sheet
        open={!!rename}
        onOpenChange={(value) => !value && setRename(null)}
        title="Rename adventure"
        footer={
          <Button
            variant="primary"
            disabled={!title.trim()}
            onClick={saveName}
          >
            Save
          </Button>
        }
      >
        <div className="px-4 pb-4">
          <Input aria-label="Title" value={title} onChange={(e) => setTitle(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && !e.nativeEvent.isComposing && saveName()} />
        </div>
      </Sheet>
    </div>
  )
}

/** What is still to be filled in before Start works, or null. */
export function startNeeds(setup: { title: string; premise: string }, fromProject: boolean, folder: string): string | null {
  const add = [!setup.title.trim() && 'a title', !fromProject && !setup.premise.trim() && 'a premise'].filter(Boolean).join(' and ')
  const parts = [add && `add ${add}`, fromProject && !folder && 'choose a project'].filter(Boolean).join(' and ')
  return parts ? `${parts[0].toUpperCase()}${parts.slice(1)} to start.` : null
}

export function AdventureNew() {
  const mounted = useRef(false)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])
  const go = useUi((s) => s.go)
  const form = useNewAdventure(formHere)
  const { setup, fromProject, busy } = form
  const [asking, setAsking] = useState<AdventureStarter | null>(null)
  const [starters, setStarters] = useState<AdventureStarter[]>([])
  const [models, setModels] = useState<Model[]>([])
  const [projects, setProjects] = useState<NovelProjectSummary[]>([])
  // The form may be older than this visit: a project that is gone by now is not chosen any more.
  const folder = projects.some((p) => p.folder === form.folder) ? form.folder : ''
  useEffect(() => {
    void Promise.all([
      link.invoke('adventure:starters'), link.invoke('writing:models'), link.invoke('novel:listProjects')
    ]).then(([ideas, availableModels, availableProjects]) => {
      setStarters(ideas)
      setModels(availableModels)
      setProjects(availableProjects)
    }).catch((e) => toast.error(adventureError(e)))
  }, [])
  const missing = startNeeds(setup, fromProject, folder)
  const start = async (): Promise<void> => {
    const answered = sendNewAdventure()
    try {
      const adventure = await link.invoke('adventure:create', setup, fromProject ? folder : null)
      answered(true)
      if (!enterCreated(adventure, mounted.current)) return
      await useAdventure.getState().play({ adventureId: adventure.id, parentId: null, input: { kind: 'start' } })
    } catch (e) {
      answered(false)
      toast.error(adventureError(e))
    }
  }
  return (
    <div className="flex h-full flex-col">
      <TopBar>
        <IconButton label="Back" onClick={() => go('adventures')}><ArrowLeft size={20} /></IconButton>
        <h1 className="text-[17px] font-semibold">New adventure</h1>
      </TopBar>
      <div className="px-safe pb-safe min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-lg space-y-4 px-4 py-4">
          {starters.length > 0 && (
            <Field label="Starter ideas">
              <div className="flex flex-wrap gap-2">
                {starters.map((starter) => (
                  <Button
                    key={starter.id}
                    onClick={() => (typedOver(form) ? setAsking(starter) : takeStarter(starter))}
                  >
                    {starter.title}
                  </Button>
                ))}
              </div>
            </Field>
          )}
          <Field inline label="From a Writing project">
            <Switch label="From a Writing project" checked={fromProject} onCheckedChange={(value) => changeNewAdventure({ fromProject: value })} />
          </Field>
          {fromProject && (
            <Field label="Project">
              <Select aria-label="Project" value={folder} onChange={(e) => changeNewAdventure({ folder: e.target.value })}>
                <option value="">Choose a project</option>
                {projects.map((project) => <option key={project.folder} value={project.folder}>{project.title}</option>)}
              </Select>
            </Field>
          )}
          <SetupFields setup={setup} setSetup={(value) => changeNewAdventure({ setup: value })} models={models} full />
          {!busy && missing && <p className="text-[13px] text-muted">{missing}</p>}
          <Button
            variant="primary"
            className="w-full"
            disabled={busy || !!missing}
            onClick={() => void start()}
          >
            Start
          </Button>
        </div>
      </div>
      <Sheet
        open={!!asking}
        onOpenChange={(value) => !value && setAsking(null)}
        title="Replace what you typed?"
        footer={
          <>
            <Button onClick={() => setAsking(null)}>Keep mine</Button>
            <Button
              variant="danger"
              onClick={() => {
                if (asking) takeStarter(asking)
                setAsking(null)
              }}
            >
              Replace
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">
          “{asking?.title}” replaces the title, genre, premise, character and tone with its own.
        </p>
      </Sheet>
    </div>
  )
}
