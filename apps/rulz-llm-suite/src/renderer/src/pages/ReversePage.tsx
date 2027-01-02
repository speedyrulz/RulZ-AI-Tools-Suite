import { Download, FileSearch, FolderOpen, GraduationCap, LoaderCircle, MessageSquare, Play, RefreshCw, Trash2 } from 'lucide-react'
import { memo, useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { toast } from 'sonner'
import { CLONE_LANGUAGES, CLONE_PIECES, outputInsideTarget, RE_DEFAULT_MODEL_ID, RE_GOALS } from '@shared/re'
import type { ReClone, ReOutcome, RePracticeInfo, ReSettings, ReSkillsInfo, ReTraceInfo } from '@shared/types'
import { OutcomeButtons } from '../components/chat/ReBanner'
import { ModeReloadBar } from '../components/models/ModeReloadBar'
import { BatchResults, BatchStart } from '../components/re/BatchRuns'
import { PracticeSets, readSavedSet, saveSet } from '../components/re/PracticeSets'
import { ConfirmDialog } from '../components/remote/ConfirmDialog'
import { Badge, Button, Field, IconButton, Input, NumberInput, Select, Switch, Textarea, Tooltip } from '../components/ui'
import { useGrowOnScroll } from '../hooks/useGrowOnScroll'
import { errorMessage, invoke, on } from '../lib/api'
import { openFolder } from '../lib/openFolder'
import { cn, formatBytes, relativeTime } from '../lib/format'
import { batchModelId } from '../lib/remote'
import { useApp } from '../stores/app'
import { useBatch } from '../stores/batch'
import { isChatBusy, useChat } from '../stores/chat'
import { practiceOf, taskRecords, useReTraces, type TaskRecord } from '../stores/reTraces'
import { useMcp } from '../stores/mcp'
import { useModels } from '../stores/models'

function Card({ title, icon, children, action }: { title: string; icon: ReactNode; children: ReactNode; action?: ReactNode }) {
  return (
    <section className="rounded-xl border border-border bg-panel">
      <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-2.5">
        <h2 className="flex items-center gap-1.5 text-[11px] font-semibold text-faint">
          {icon}
          {title}
        </h2>
        {action}
      </div>
      <div className="space-y-3 p-4">{children}</div>
    </section>
  )
}

const baseName = (p: string): string => p.split(/[\\/]/).filter(Boolean).at(-1) ?? p

export function ReversePage() {
  const settings = useApp((s) => s.settings)
  const update = useApp((s) => s.updateSettings)
  const models = useModels((s) => s.models)
  const activeModelId = useModels((s) => s.activeModelId)
  if (!settings) return null
  const re = settings.re
  // Sessions start with the model chosen here when it is in the library, else with the active one.
  const sessionModelId = re.modelId && models.some((m) => m.id === re.modelId) ? re.modelId : activeModelId
  const setRe = <K extends keyof ReSettings>(key: K, value: ReSettings[K]): void => void update({ re: { ...re, [key]: value } })

  return (
    <div className="flex h-full flex-col">
    <ModeReloadBar modelId={sessionModelId} mode="re" />
    <div className="min-h-0 flex-1 overflow-y-auto">
      <div className="mx-auto max-w-5xl space-y-4 px-6 py-5">
        <div>
          <h1 className="font-[family-name:var(--font-display)] text-base font-semibold">Reverse Engineering</h1>
          <div className="text-xs text-muted">
            Analyse programs with a local model and the REA tools. Sessions are recorded as they run; grade them, then export the
            good ones as fine-tuning data so the model gets better at this.
          </div>
        </div>
        <ToolStatus />
        <NewSession re={re} />
        <Practice re={re} setRe={setRe} />
        <BatchResults />
        <Sessions />
        <Card title="Options" icon={null}>
          <Field inline label="Record new sessions" hint="Saves exactly what the model sees and writes in each round, for training.">
            <Switch checked={re.collect} onCheckedChange={(v) => setRe('collect', v)} />
          </Field>
          <Field
            inline
            label="Run static-analysis tools without asking"
            hint="REA tools that only read the target (decompile, search, list, annotate), plus calc and the file tools. Tools that run programs, attach debuggers or reach devices still ask."
          >
            <Switch checked={re.autoApproveStatic} onCheckedChange={(v) => setRe('autoApproveStatic', v)} />
          </Field>
          <Field
            inline
            label="Record sessions from other apps"
            hint="RulZ Coding Agent (with its reverse-engineering training switch on) marks its requests to the API server; they are recorded here and listed under Sessions for grading."
          >
            <Switch checked={re.recordApi} onCheckedChange={(v) => setRe('recordApi', v)} />
          </Field>
          <Field inline label="Most tool rounds per reply" hint="An RE answer often takes 20–60 tool calls.">
            <div className="w-24">
              <NumberInput value={re.maxToolRounds} min={1} max={500} onChange={(v) => setRe('maxToolRounds', v ?? 80)} />
            </div>
          </Field>
          <Field inline label="Most tool rounds in a clone session" hint="Rebuilding a program takes many more rounds: studying it, then writing each file.">
            <div className="w-24">
              <NumberInput value={re.cloneMaxToolRounds} min={1} max={2000} onChange={(v) => setRe('cloneMaxToolRounds', v ?? 400)} />
            </div>
          </Field>
          <Field inline label="Tool description budget (tokens)" hint="How many tool descriptions stay loaded at once in on-demand mode.">
            <div className="w-24">
              <NumberInput value={re.toolBudgetTokens} min={500} max={200000} onChange={(v) => setRe('toolBudgetTokens', v ?? 16000)} />
            </div>
          </Field>
          <Field
            inline
            label="Function triage"
            hint="Interactive and clone sessions get rulz__rank_functions: it ranks the open program's functions for the goal by their API calls, strings and constants, with library code last. The first call decompiles the program once with REA (a few minutes on a large one). With a document-folder embedding model chosen, it also ranks by closeness to the goal, on the CPU unless that model has GPU layers set. Batch runs have their own switch."
          >
            <Switch checked={re.triage} onCheckedChange={(v) => setRe('triage', v)} />
          </Field>
          <SkillsOptions re={re} setRe={setRe} />
        </Card>
      </div>
    </div>
    </div>
  )
}

/** Skills for RE sessions: the switch, the user's own folder, and what the library holds. */
function SkillsOptions({ re, setRe }: { re: ReSettings; setRe: <K extends keyof ReSettings>(key: K, value: ReSettings[K]) => void }) {
  const [info, setInfo] = useState<ReSkillsInfo | null>(null)
  const [dirDraft, setDirDraft] = useState(re.skillsDir)
  useEffect(() => setDirDraft(re.skillsDir), [re.skillsDir])
  // Re-read when the folder changes; main waits for the settings save before it answers.
  useEffect(() => {
    let live = true
    void invoke('re:skills', true).then((i) => live && setInfo(i)).catch(() => live && setInfo(null))
    return () => {
      live = false
    }
  }, [re.skillsDir])
  return (
    <>
      <Field
        inline
        label="Offer skills to the model"
        hint="The system prompt of interactive and clone sessions lists the skills, and the model loads one with rulz__load_skill when the task needs it. Practice tasks and batch runs have their own switch."
      >
        <Switch checked={re.skills} onCheckedChange={(v) => setRe('skills', v)} />
      </Field>
      <Field label="Your skills folder (optional)" hint="A folder with one subfolder per skill, each holding a SKILL.md with a name and description at its top. Your skills replace bundled ones of the same name.">
        <div className="flex gap-2">
          <Input
            className="font-mono text-xs"
            value={dirDraft}
            placeholder="No folder"
            onChange={(e) => setDirDraft(e.target.value)}
            onBlur={() => dirDraft.trim() !== re.skillsDir && setRe('skillsDir', dirDraft.trim())}
            onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
          />
          <Button
            aria-label="Choose the skills folder"
            title="Choose the skills folder"
            onClick={async () => {
              const p = await invoke('dialog:pickFolder', { title: 'Your skills folder', defaultPath: re.skillsDir || undefined })
              if (p) setRe('skillsDir', p)
            }}
          >
            <FolderOpen size={14} />
          </Button>
        </div>
      </Field>
      <div className="text-xs text-muted">
        {info ? `${info.count} skill${info.count === 1 ? '' : 's'} (${info.bundled} bundled, ${info.user} yours)` : 'Reading skills…'}. The bundled skills come from REAP, REA Investigation Prompts (MIT licence):{' '}
        <a className="text-link underline" href="https://github.com/JoasASantos/REA-Prompts" target="_blank" rel="noreferrer">
          github.com/JoasASantos/REA-Prompts
        </a>
      </div>
    </>
  )
}

function ToolStatus() {
  const servers = useMcp((s) => s.servers)
  const setPage = useApp((s) => s.setPage)
  const [calc, setCalc] = useState<{ available: boolean; python: string | null } | null>(null)
  useEffect(() => {
    void invoke('re:calcStatus').then(setCalc).catch(() => undefined)
  }, [])
  const rea = servers.find((s) => s.name === 'rea')
  const calcServer = servers.find((s) => s.name === 'calc')
  const chip = (label: string, ok: boolean, detail: string) => (
    <Tooltip content={detail}>
      <span className={cn('flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11.5px]', ok ? 'border-ok/30 text-ok' : 'border-warn/40 text-warn')}>
        <span className={cn('size-1.5 rounded-full', ok ? 'bg-ok' : 'bg-warn')} />
        {label}
      </span>
    </Tooltip>
  )
  return (
    <div className="flex flex-wrap items-center gap-2">
      {chip(
        rea ? `REA: ${rea.state === 'connected' ? `${rea.tools.length} tools` : rea.state}` : 'REA: not configured',
        rea?.state === 'connected',
        rea
          ? rea.error ?? 'The reverse-engineering MCP server from mcp.json.'
          : 'Add a server named "rea" to mcp.json on the MCP Tools page (command "npx", args ["-y", "rea-agents@<version>", "mcp"]).'
      )}
      {chip(
        calcServer ? `calc: ${calcServer.state}` : 'calc: needs Python 3',
        calcServer?.state === 'connected',
        calc?.available
          ? `Sandboxed calculator for hash rounds, XOR decoding and bit math (${calc.python}).`
          : 'The calculator runs on Python 3, which was not found on PATH. Without it the model has to do 32-bit math in its head.'
      )}
      <Button size="sm" variant="ghost" onClick={() => setPage('mcp')}>
        MCP Tools
      </Button>
    </div>
  )
}

function useModelChoice(): [string, (id: string) => void, { id: string; name: string }[]] {
  const models = useModels((s) => s.models)
  const reModel = useApp((s) => s.settings?.re.modelId ?? RE_DEFAULT_MODEL_ID)
  const update = useApp((s) => s.updateSettings)
  const re = useApp((s) => s.settings?.re)
  const list = models.filter((m) => !m.error).map((m) => ({ id: m.id, name: m.remote ? `${m.name} (vast.ai)` : m.cloud ? `${m.name} (OpenRouter)` : m.id }))
  const choose = (id: string): void => {
    if (re) void update({ re: { ...re, modelId: id } })
  }
  return [reModel, choose, list]
}

function ModelSelect() {
  const [modelId, choose, list] = useModelChoice()
  const missing = !!modelId && !list.some((m) => m.id === modelId)
  return (
    // The app's first choice is a file most people do not have: only a model the user chose is worth a note when it is gone.
    <Field label="Model" hint={missing && modelId !== RE_DEFAULT_MODEL_ID ? `${modelId.split(/[\\/]/).pop()} is not in your models folder; the loaded model is used.` : 'Loaded on start if needed.'}>
      <Select value={missing ? '' : modelId} onChange={(e) => choose(e.target.value)}>
        <option value="">The loaded model</option>
        {list.map((m) => (
          <option key={m.id} value={m.id}>
            {m.name}
          </option>
        ))}
      </Select>
    </Field>
  )
}

/** A row of preset buttons that fill a text box; the one matching the text is highlighted. */
function ChipRow({ items, value, onPick }: { items: { label: string; text: string }[]; value: string; onPick: (text: string) => void }) {
  return (
    <div className="mb-1.5 flex flex-wrap gap-1">
      {items.map((g) => (
        <button
          key={g.label}
          aria-pressed={value === g.text}
          onClick={() => onPick(g.text)}
          className={cn(
            'rounded-md border px-2 py-0.5 text-[11.5px] transition-colors',
            value === g.text ? 'border-accent/50 bg-accent-soft text-accent-text' : 'border-border text-muted hover:bg-hover hover:text-text'
          )}
        >
          {g.label}
        </button>
      ))}
    </div>
  )
}

function NewSession({ re }: { re: ReSettings }) {
  const startRe = useChat((s) => s.startRe)
  const busy = useChat((s) => isChatBusy(s))
  const [target, setTarget] = useState('')
  const [goal, setGoal] = useState(RE_GOALS[0].text)
  const [collect, setCollect] = useState(re.collect)
  useEffect(() => setCollect(re.collect), [re.collect])
  const [mode, setMode] = useState<'analyse' | 'clone'>('analyse')
  const [scope, setScope] = useState<ReClone['scope']>('pieces')
  const [pieces, setPieces] = useState(CLONE_PIECES[0].text)
  const [fullNotes, setFullNotes] = useState('')
  const [language, setLanguage] = useState('')
  const [outputDir, setOutputDir] = useState('')
  const pickOutput = async (): Promise<void> => {
    const p = await invoke('dialog:pickFolder', { title: 'Folder for the cloned code' })
    if (p) setOutputDir(p)
  }
  // Main refuses every write inside the target, so the output folder must be outside it.
  const sameFolder = outputInsideTarget(outputDir, target)
  const cloneReady = !!outputDir.trim() && !sameFolder && (scope === 'full' || !!pieces.trim())
  const start = (): void => {
    const clone: ReClone | undefined =
      mode === 'clone' ? { scope, details: scope === 'full' ? fullNotes : pieces, language, outputDir: outputDir.trim() } : undefined
    void startRe({ target: target.trim(), goal: clone ? `Clone (${scope === 'full' ? 'whole program' : 'pieces'})` : goal, collect, modelId: re.modelId || null, clone })
  }

  const pickFile = async (): Promise<void> => {
    const p = await invoke('dialog:pickFile', {
      title: 'Choose the program or file to analyse',
      filters: [
        { name: 'Programs and libraries', extensions: ['exe', 'dll', 'sys', 'so', 'dylib', 'elf', 'bin', 'apk', 'jar', 'dex', 'wasm', 'node'] },
        { name: 'All files', extensions: ['*'] }
      ]
    })
    if (p) setTarget(p)
  }
  const pickFolder = async (): Promise<void> => {
    const p = await invoke('dialog:pickFolder', { title: 'Choose the app folder to analyse' })
    if (p) setTarget(p)
  }

  return (
    <Card title="New session" icon={<FileSearch size={12} />}>
      <Field label="Target">
        <div
          className="flex gap-2"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault()
            const f = e.dataTransfer.files[0]
            if (f) setTarget(window.rulz.pathForFile(f))
          }}
        >
          <Input
            className="font-mono text-xs"
            value={target}
            placeholder="C:\path\to\program.exe (or drop a file here)"
            onChange={(e) => setTarget(e.target.value)}
          />
          <Button onClick={() => void pickFile()}>File…</Button>
          <Button onClick={() => void pickFolder()}>Folder…</Button>
        </div>
      </Field>
      <div className="flex gap-1 rounded-lg border border-border bg-panel-2/50 p-0.5 text-[12.5px]">
        {(
          [
            ['analyse', 'Analyse', 'Explain what it does and find specific answers'],
            ['clone', 'Clone', 'Rebuild pieces of it, or all of it, as new source code']
          ] as const
        ).map(([value, label, hint]) => (
          <Tooltip key={value} content={hint}>
            <button
              aria-pressed={mode === value}
              onClick={() => setMode(value)}
              className={cn('flex-1 rounded-md px-3 py-1 transition-colors', mode === value ? 'bg-accent-soft text-accent-text' : 'text-muted hover:bg-hover hover:text-text')}
            >
              {label}
            </button>
          </Tooltip>
        ))}
      </div>
      {mode === 'analyse' ? (
        <Field label="What to find out" hint="{target} is replaced by the path.">
          <ChipRow items={RE_GOALS} value={goal} onPick={setGoal} />
          <Textarea rows={3} value={goal} onChange={(e) => setGoal(e.target.value)} />
        </Field>
      ) : (
        <>
          <Field label="What to clone">
            <div className="mb-1.5 flex gap-4 text-[12.5px]">
              {(
                [
                  ['pieces', 'Specific pieces'],
                  ['full', 'The whole program']
                ] as const
              ).map(([value, label]) => (
                <label key={value} className="flex items-center gap-1.5">
                  <input type="radio" name="clone-scope" checked={scope === value} onChange={() => setScope(value)} />
                  {label}
                </label>
              ))}
            </div>
            {scope === 'pieces' ? (
              <>
                <ChipRow items={CLONE_PIECES} value={pieces} onPick={setPieces} />
                <Textarea rows={3} value={pieces} placeholder="Which parts to rebuild, as exactly as you can say it" onChange={(e) => setPieces(e.target.value)} />
              </>
            ) : (
              <Textarea
                rows={2}
                value={fullNotes}
                placeholder="Optional: anything to keep, change or leave out (for example: no auto-updater, command-line only)"
                onChange={(e) => setFullNotes(e.target.value)}
              />
            )}
          </Field>
          <div className="grid grid-cols-[10rem_1fr] gap-4">
            <Field label="Language">
              <Select value={language} onChange={(e) => setLanguage(e.target.value)}>
                {CLONE_LANGUAGES.map((l) => (
                  <option key={l} value={l}>
                    {l || 'Same as the original'}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label="Output folder" hint={sameFolder ? 'Pick a folder outside the target: nothing can be written inside it.' : 'The session can write only here.'}>
              <div className="flex gap-2">
                <Input className="font-mono text-xs" value={outputDir} placeholder="C:\path\to\clone" onChange={(e) => setOutputDir(e.target.value)} />
                <Button onClick={() => void pickOutput()}>Folder…</Button>
              </div>
            </Field>
          </div>
          <div className="text-[11.5px] text-faint">
            Clone sessions can run up to {re.cloneMaxToolRounds} tool rounds and keep NOTES.md and README.md in the output folder. Only clone software
            you have the right to.
          </div>
        </>
      )}
      <div className="grid grid-cols-[1fr_auto] items-end gap-4">
        <ModelSelect />
        <label className="flex h-8.5 items-center gap-2 text-[13px]">
          <Switch checked={collect} onCheckedChange={setCollect} />
          Record for training
        </label>
      </div>
      <div className="flex justify-end">
        <Button
          variant="primary"
          disabled={!target.trim() || busy || (mode === 'analyse' ? !goal.trim() : !cloneReady)}
          onClick={start}
        >
          <Play size={14} /> {mode === 'clone' ? 'Start cloning' : 'Start session'}
        </Button>
      </div>
    </Card>
  )
}

function Practice({ re, setRe }: { re: ReSettings; setRe: <K extends keyof ReSettings>(key: K, value: ReSettings[K]) => void }) {
  const summaries = useChat((s) => s.summaries)
  const startRe = useChat((s) => s.startRe)
  const busy = useChat((s) => isChatBusy(s))
  const batchActive = useBatch((s) => !!s.activeId || s.starting)
  const runs = useBatch((s) => s.runs)
  useEffect(() => void useBatch.getState().init(), [])
  const models = useModels((s) => s.models)
  const activeModelId = useModels((s) => s.activeModelId)
  // The model a task would start with: its results are the ones shown.
  const modelId = batchModelId(re.modelId, models, activeModelId)
  const modelName = models.find((m) => m.id === modelId)?.name ?? modelId
  const [info, setInfo] = useState<RePracticeInfo | null>(null)
  const [family, setFamily] = useState('')
  const [chosenSet, setChosenSet] = useState(readSavedSet)
  const [starting, setStarting] = useState(false)
  const [kitDraft, setKitDraft] = useState(re.kitDir)
  useEffect(() => setKitDraft(re.kitDir), [re.kitDir])

  const refresh = useCallback(() => {
    void invoke('re:practiceList', re.kitDir)
      .then(setInfo)
      .catch((e) => setInfo({ kitDir: re.kitDir, tasks: [], sets: [], error: errorMessage(e) }))
  }, [re.kitDir])
  useEffect(refresh, [refresh])
  // A set another app generated, or one started here before the page was left.
  useEffect(() => on('re:setsChanged', refresh), [refresh])

  // The chosen set, or the first one when it is gone (removed, or another kit folder).
  const setId = info?.sets.find((s) => s.id === chosenSet)?.id ?? info?.sets[0]?.id ?? ''
  const setTasks = useMemo(() => (info?.tasks ?? []).filter((t) => t.set === setId), [info, setId])
  const chooseSet = (id: string): void => {
    setChosenSet(id)
    saveSet(id)
    setFamily('')
  }

  // Other apps' practice sessions have no chat here; they come from the recorded sessions.
  const traces = useReTraces((s) => s.traces)
  useEffect(() => useReTraces.getState().init(), [])

  const byTask = useMemo(
    () => taskRecords(practiceOf(modelId, { summaries, traces, runs, models })),
    [modelId, summaries, traces, runs, models]
  )

  const families = useMemo(() => {
    const out = new Map<string, { total: number } & Record<TaskRecord['status'], number>>()
    for (const t of setTasks) {
      const f = out.get(t.family) ?? { total: 0, solved: 0, failed: 0, tried: 0 }
      f.total++
      const r = byTask.get(t.id)
      if (r) f[r.status]++
      out.set(t.family, f)
    }
    return [...out.entries()].sort((a, b) => a[0].localeCompare(b[0]))
  }, [setTasks, byTask])

  const startNext = async (): Promise<void> => {
    const tasks = setTasks.filter((t) => !family || t.family === family)
    // Unsolved tasks, fewest attempts first, so each task gets tried before any is retried.
    const next = tasks
      .filter((t) => byTask.get(t.id)?.status !== 'solved')
      .sort((a, b) => (byTask.get(a.id)?.attempts ?? 0) - (byTask.get(b.id)?.attempts ?? 0))[0]
    if (!next) return void toast.success(`${modelName ? `${modelName} has solved every` : 'Every'} practice task in this selection${modelName ? '' : ' is solved'}. Generate a new set.`)
    setStarting(true)
    try {
      const p = await invoke('re:practicePrepare', re.kitDir, next.id)
      await startRe({
        target: p.target,
        goal: p.prompt,
        collect: re.collect,
        modelId: re.modelId || null,
        title: `Practice: ${next.id}`,
        practice: { taskId: next.id, family: p.family, tier: p.tier, ...p.source, kitDir: re.kitDir },
        skills: re.practiceSkills === true
      })
    } catch (e) {
      toast.error(errorMessage(e))
    } finally {
      setStarting(false)
    }
  }

  return (
    <Card
      title="Practice tasks"
      icon={<GraduationCap size={12} />}
      action={<IconButton size="sm" label="Reload tasks" onClick={refresh}><RefreshCw size={13} /></IconButton>}
    >
      <div className="text-xs text-muted">
        Targets from the RE training kit with known answers. Each session copies the task's binary to a fresh folder, and the
        model's final <span className="font-mono">ANSWER:</span> line is checked automatically, so only verified successes need to
        go into training.
      </div>
      <Field label="Kit folder">
        <div className="flex gap-2">
          <Input
            className="font-mono text-xs"
            value={kitDraft}
            onChange={(e) => setKitDraft(e.target.value)}
            onBlur={() => kitDraft.trim() !== re.kitDir && setRe('kitDir', kitDraft.trim())}
            onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
          />
          <Button
            aria-label="Choose the training kit folder"
            title="Choose the training kit folder"
            onClick={async () => {
              const p = await invoke('dialog:pickFolder', { title: 'RE training kit folder', defaultPath: re.kitDir })
              if (p) setRe('kitDir', p)
            }}
          >
            <FolderOpen size={14} />
          </Button>
        </div>
      </Field>
      {/* Shown with the error too: a kit with no tasks yet gets its first set from here. */}
      {info && <PracticeSets info={info} setId={setId} onSet={chooseSet} onInfo={setInfo} />}
      {info?.error ? (
        <div className="rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn-text">{info.error}</div>
      ) : (
        <>
          {info?.warning && <div className="rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn-text">{info.warning}</div>}
          <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-2">
            {families.map(([f, c]) => (
              <button
                key={f}
                onClick={() => setFamily(family === f ? '' : f)}
                className={cn(
                  'rounded-lg border px-3 py-2 text-left transition-colors',
                  family === f ? 'border-accent/60 bg-accent-soft' : 'border-border hover:bg-hover'
                )}
              >
                <div className="text-[13px] font-medium">{f}</div>
                <div className="text-[11px] text-faint tabular-nums">
                  {c.solved}/{c.total} solved · {c.failed} failed
                  {c.tried > 0 && ` · ${c.tried} not graded`}
                </div>
              </button>
            ))}
          </div>
          {family && <TaskChips tasks={setTasks.filter((t) => t.family === family)} byTask={byTask} />}
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs text-faint">
              {info ? `${setTasks.length} tasks` : 'Reading tasks…'}
              {family && ` · only ${family}`}
              {modelName ? ` · results of ${modelName}` : ' · results of all models'}
            </div>
            <div className="flex items-center gap-3">
              <Tooltip content="The model's system prompt lists the RE skills and it can load them with rulz__load_skill. Off by default, so tasks stay comparable with earlier ones.">
                <label className="flex items-center gap-1.5 text-[12.5px]">
                  <Switch checked={re.practiceSkills === true} onCheckedChange={(v) => setRe('practiceSkills', v)} /> Skills
                </label>
              </Tooltip>
              <Button variant="primary" disabled={!setTasks.length || busy || starting || batchActive} onClick={() => void startNext()}>
                {starting ? <LoaderCircle size={14} className="animate-spin" /> : <Play size={14} />} Start next task
              </Button>
            </div>
          </div>
          {!!setTasks.length && <BatchStart tasks={setTasks} family={family} kitDir={re.kitDir} />}
        </>
      )}
    </Card>
  )
}

const TASK_STATUS: Record<TaskRecord['status'] | 'new', { label: string; className: string }> = {
  solved: { label: 'Solved', className: 'border-ok/30 text-ok' },
  failed: { label: 'Failed', className: 'border-danger/40 text-danger' },
  tried: { label: 'Tried, not graded', className: 'border-warn/40 text-warn' },
  new: { label: 'Not tried', className: 'border-border text-faint' }
}

/** Every task of a family, colored by what came of it. */
function TaskChips({ tasks, byTask }: { tasks: RePracticeInfo['tasks']; byTask: Map<string, TaskRecord> }) {
  return (
    <div className="flex max-h-40 flex-wrap gap-1 overflow-y-auto rounded-lg border border-border bg-panel-2/50 p-2">
      {tasks.map((t) => {
        const r = byTask.get(t.id)
        const st = TASK_STATUS[r?.status ?? 'new']
        return (
          <Tooltip key={t.id} content={r ? `${st.label}, ${r.attempts} session${r.attempts === 1 ? '' : 's'}` : st.label}>
            <span className={cn('rounded-md border px-1.5 py-0.5 font-mono text-[11.5px]', st.className)}>
              {t.id}
              <span className="sr-only">: {st.label}</span>
            </span>
          </Tooltip>
        )
      })}
    </div>
  )
}

interface SessionRow {
  id: string
  title: string
  target: string
  updatedAt: number
  outcome: ReOutcome
  trace?: ReTraceInfo
  /** The app that ran it through the API server; unset for chats here. */
  client?: string
}

const OUTCOME_LABEL: Record<ReOutcome, string> = { unrated: 'Not graded', solved: 'Solved', partial: 'Partial', failed: 'Failed' }

const gradeApi = (id: string, outcome: ReOutcome): void => {
  void invoke('re:setApiOutcome', id, outcome)
    .then(useReTraces.getState().refresh)
    .catch((e) => toast.error(errorMessage(e)))
}

interface DeletingSession {
  id: string
  title: string
  /** It is a chat here, which stays. */
  chat: boolean
}

/** One session of the list, given only plain values: any saved chat makes a new list, and new trace objects with it. */
const SessionTr = memo(function SessionTr({
  id,
  title,
  target,
  when,
  outcome,
  client,
  recorded,
  responses,
  toolRounds,
  bytes,
  trimmed,
  onDelete
}: {
  id: string
  title: string
  target: string
  /** When it was last worked on, as text, so that it moves on when the list is drawn. */
  when: string
  outcome: ReOutcome
  /** The app that ran it through the API server; unset for chats here. */
  client?: string
  /** It has recorded data; the counts below are of that. */
  recorded: boolean
  responses: number
  toolRounds: number
  bytes: number
  trimmed: boolean
  /** Asks first. The same function at every drawing, so the row is not drawn again for it. */
  onDelete: (s: DeletingSession) => void
}) {
  return (
    <tr className="border-t border-border/60 hover:bg-hover/40">
      <td className="max-w-0 px-3 py-1.5">
        <div className="flex items-center gap-1.5">
          <span className="truncate">{title}</span>
          {client && <Badge tone="accent">{client}</Badge>}
        </div>
        <div className="truncate font-mono text-xs text-faint" title={target}>
          {target ? baseName(target) : ''} · {when}
        </div>
      </td>
      <td className="px-2 py-1.5 text-right whitespace-nowrap text-muted tabular-nums">
        {recorded ? (
          <Tooltip content={`${responses} model replies, ${toolRounds} with tool calls, ${formatBytes(bytes)}${trimmed ? '; context was trimmed' : ''}`}>
            <span>
              {toolRounds} rounds {trimmed && <Badge tone="warn">trimmed</Badge>}
            </span>
          </Tooltip>
        ) : (
          <span className="text-faint">—</span>
        )}
      </td>
      <td className="px-2 py-1.5">
        <OutcomeButtons id={id} outcome={outcome} size="sm" onChange={client !== undefined ? (o) => gradeApi(id, o) : undefined} />
      </td>
      <td className="px-2 py-1.5">
        <div className="flex justify-end gap-0.5">
          {client === undefined && (
            <IconButton
              size="sm"
              label="Open in chat"
              onClick={async () => {
                await useChat.getState().open(id)
                useApp.getState().setPage('chat')
              }}
            >
              <MessageSquare size={13} />
            </IconButton>
          )}
          <IconButton
            size="sm"
            label={client === undefined ? 'Delete recorded data (keeps the chat)' : 'Delete this session and its recorded data'}
            disabled={!recorded}
            onClick={() => onDelete({ id, title, chat: client === undefined })}
          >
            <Trash2 size={13} />
          </IconButton>
        </div>
      </td>
    </tr>
  )
})

function Sessions() {
  const summaries = useChat((s) => s.summaries)
  const list = useReTraces((s) => s.traces)
  const traces = useMemo(() => new Map(list.map((t) => [t.conversationId, t])), [list])
  const [filter, setFilter] = useState<ReOutcome | 'all'>('all')
  const [outcomes, setOutcomes] = useState<ReOutcome[]>(['solved'])
  const [skipTrimmed, setSkipTrimmed] = useState(true)
  const [maxPerTask, setMaxPerTask] = useState(2)
  const [skipModels, setSkipModels] = useState<string[]>([])
  const [exporting, setExporting] = useState(false)
  const [deleting, setDeleting] = useState<DeletingSession | null>(null)

  const refresh = useReTraces((s) => s.refresh)
  // Summaries change as sessions run, so the recorded counts follow them; other apps' sessions
  // announce themselves, which the store follows.
  useEffect(() => useReTraces.getState().init(), [])
  useEffect(refresh, [refresh, summaries])

  // Chats with RE details, then sessions other apps ran through the API server.
  const all: SessionRow[] = [
    ...summaries
      .filter((s) => s.reOutcome)
      .map((s) => ({ id: s.id, title: s.title, target: s.reTarget ?? '', updatedAt: s.updatedAt, outcome: s.reOutcome!, trace: traces.get(s.id) })),
    ...[...traces.values()]
      .filter((t) => t.api)
      .map((t) => ({ id: t.conversationId, title: t.api!.title || t.api!.goal || 'Untitled session', target: t.api!.target, updatedAt: t.updatedAt, outcome: t.api!.outcome, trace: t, client: t.api!.client }))
  ]
  const sessions = all.filter((s) => filter === 'all' || s.outcome === filter)
  // The box shows about ten of them. All rows of thousands of sessions held up leaving the page and took much memory.
  const { shown, rest } = useGrowOnScroll(sessions.length, 20, 60, 49)
  const count = (o: ReOutcome): number => all.filter((s) => s.outcome === o).length
  const graded = all.filter((s) => outcomes.includes(s.outcome) && s.trace)
  // The models of the sessions that could be exported, with how many sessions each one replied in.
  const models = new Map<string, number>()
  for (const s of graded) for (const m of s.trace!.models) models.set(m, (models.get(m) ?? 0) + 1)
  const skip = skipModels.filter((m) => models.has(m))
  const exportable = graded.filter((s) => !s.trace!.models.some((m) => skip.includes(m))).length

  const doExport = async (): Promise<void> => {
    const dir = await invoke('dialog:pickFolder', { title: 'Folder for train.jsonl' })
    if (!dir) return
    setExporting(true)
    try {
      const r = await invoke('re:export', { outDir: dir, outcomes, skipTrimmed, maxPerTask, skipModels: skip })
      const dropped = Object.entries(r.dropped)
        .map(([why, n]) => `${n} × ${why}`)
        .join('\n')
      toast.success(`Exported ${r.kept} sample${r.kept === 1 ? '' : 's'} to ${r.files[0]}`, {
        description: dropped ? `Left out:\n${dropped}` : undefined,
        duration: 15000,
        action: { label: 'Show', onClick: () => void invoke('shell:showItem', r.files[0]) }
      })
    } catch (e) {
      toast.error(`Export failed: ${errorMessage(e)}`)
    } finally {
      setExporting(false)
    }
  }

  return (
    <Card
      title="Sessions and training data"
      icon={<MessageSquare size={12} />}
      action={
        <Button size="sm" variant="ghost" onClick={() => void openFolder(invoke('re:dataFolder'))}>
          <FolderOpen size={13} /> Data folder
        </Button>
      }
    >
      <div className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
        {(['all', 'unrated', 'solved', 'partial', 'failed'] as const).map((o) => (
          <button
            key={o}
            aria-pressed={filter === o}
            onClick={() => setFilter(o)}
            className={cn('rounded-md border px-2 py-0.5', filter === o ? 'border-accent/50 bg-accent-soft text-accent-text' : 'border-border text-muted hover:bg-hover')}
          >
            {o === 'all' ? `All (${all.length})` : `${OUTCOME_LABEL[o]} (${count(o)})`}
          </button>
        ))}
      </div>
      {sessions.length === 0 ? (
        <div className="py-4 text-center text-xs text-faint">No sessions here yet.</div>
      ) : (
        <div className="max-h-96 overflow-y-auto rounded-lg border border-border">
          <table className="w-full text-[12px]">
            <thead className="sticky top-0 bg-panel-2 text-xs text-faint">
              <tr>
                <th className="px-3 py-1.5 text-left font-medium">Session</th>
                <th className="px-2 py-1.5 text-right font-medium">Recorded</th>
                <th className="px-2 py-1.5 text-left font-medium">Grade</th>
                <th className="w-16" />
              </tr>
            </thead>
            <tbody>
              {sessions.slice(0, shown).map((s) => (
                <SessionTr
                  key={s.id}
                  id={s.id}
                  title={s.title}
                  target={s.target}
                  when={relativeTime(s.updatedAt)}
                  outcome={s.outcome}
                  client={s.client}
                  recorded={!!s.trace}
                  responses={s.trace?.responses ?? 0}
                  toolRounds={s.trace?.toolRounds ?? 0}
                  bytes={s.trace?.bytes ?? 0}
                  trimmed={!!s.trace?.trimmed}
                  onDelete={setDeleting}
                />
              ))}
              {shown < sessions.length && <tr {...rest} />}
            </tbody>
          </table>
        </div>
      )}
      <ConfirmDialog
        open={!!deleting}
        title={deleting?.chat ? 'Delete the recorded data?' : 'Delete this session?'}
        lines={[
          deleting?.chat
            ? `The training data recorded for “${deleting.title}” is deleted. The chat stays.`
            : `“${deleting?.title}” and its recorded data are deleted. This app has no chat of it.`,
          'The data goes to the Recycle Bin. If Windows cannot move it there, it is deleted for good.'
        ]}
        confirmLabel="Delete"
        variant="danger"
        onCancel={() => setDeleting(null)}
        onConfirm={async () => {
          if (!deleting) return
          setDeleting(null)
          await invoke('re:deleteTrace', deleting.id).catch((e) => toast.error(errorMessage(e)))
          refresh()
        }}
      />

      <div className="rounded-lg border border-border bg-panel-2/50 p-3">
        <div className="mb-2 text-[13px] font-medium">Export for fine-tuning</div>
        <div className="mb-2 text-[11.5px] text-muted">
          Writes <span className="font-mono">train.jsonl</span> in the RE training kit's format (OpenAI / Hugging Face chat:
          messages, tools, meta; thinking in <span className="font-mono">reasoning_content</span>). Each sample is the exact context
          the model worked in. Training on its own verified successes only is what makes it better.
        </div>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px]">
          <span className="flex items-center gap-2">
            Include
            {(['solved', 'partial'] as const).map((o) => (
              <label key={o} className="flex items-center gap-1">
                <input
                  type="checkbox"
                  checked={outcomes.includes(o)}
                  onChange={(e) => setOutcomes(e.target.checked ? [...outcomes, o] : outcomes.filter((x) => x !== o))}
                />
                {OUTCOME_LABEL[o]}
              </label>
            ))}
          </span>
          <label className="flex items-center gap-1.5">
            <Switch checked={skipTrimmed} onCheckedChange={setSkipTrimmed} /> Leave out trimmed sessions
          </label>
          <span className="flex items-center gap-1.5">
            Per practice task, at most
            <span className="w-16">
              <NumberInput aria-label="Per practice task, at most" value={maxPerTask} min={0} max={100} onChange={(v) => setMaxPerTask(v ?? 0)} />
            </span>
          </span>
          {(models.size > 1 || skip.length > 0) && (
            <span className="flex w-full flex-wrap items-center gap-x-3 gap-y-1">
              <Tooltip content="A session in which several models replied is exported only when all of them are ticked.">
                <span>Models</span>
              </Tooltip>
              {[...models]
                .sort((a, b) => a[0].localeCompare(b[0]))
                .map(([m, n]) => (
                  <label key={m} className="flex max-w-full min-w-0 items-center gap-1">
                    <input
                      type="checkbox"
                      checked={!skip.includes(m)}
                      onChange={(e) => setSkipModels(e.target.checked ? skipModels.filter((x) => x !== m) : [...skipModels, m])}
                    />
                    <span className="truncate" title={m}>
                      {m}
                    </span>
                    <span className="text-faint">({n})</span>
                  </label>
                ))}
            </span>
          )}
          <div className="flex-1" />
          <Button variant="primary" disabled={!outcomes.length || exporting || !exportable} onClick={() => void doExport()}>
            {exporting ? <LoaderCircle size={14} className="animate-spin" /> : <Download size={14} />} Export {exportable} session
            {exportable === 1 ? '' : 's'}
          </Button>
        </div>
      </div>
    </Card>
  )
}
