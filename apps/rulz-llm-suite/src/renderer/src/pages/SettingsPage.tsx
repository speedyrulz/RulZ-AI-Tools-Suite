import { CircleAlert, CircleCheck, FolderOpen, FolderSearch, RefreshCw } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { LoadConfig, SamplingParams } from '@shared/types'
import { ThinkingFields, VarietyFields } from '../components/chat/InferencePanel'
import { LoadSettingsForm } from '../components/models/LoadSettingsForm'
import { IgnoredMachinesSection } from '../components/remote/IgnoredMachines'
import { EngineUpdateSection } from '../components/settings/EngineUpdateSection'
import { FastResumeSection } from '../components/settings/FastResumeSection'
import { PhoneAccessSection } from '../components/settings/PhoneAccessSection'
import { WebToolsSection } from '../components/settings/WebToolsSection'
import { PythonToolSection } from '../components/settings/PythonToolSection'
import { RagSection } from '../components/settings/RagSection'
import { VoiceSection } from '../components/settings/VoiceSection'
import { Button, Field, Input, Kbd, Select, Switch, Textarea } from '../components/ui'
import { usePageTarget } from '../hooks/usePageTarget'
import { SHORTCUTS } from '../hooks/useShortcuts'
import { invoke } from '../lib/api'
import { useApp } from '../stores/app'

/** The page's sections in order, for the "On this page" links; each Card's id is its entry here. */
const SECTIONS = [
  ['engine', 'Engine'],
  ['models', 'Models'],
  ['load', 'Default load settings'],
  ['chats', 'New chats'],
  ['web', 'Web tools'],
  ['python', 'Python tool'],
  ['documents', 'Document folders'],
  ['voice', 'Voice'],
  ['writing', 'Writing'],
  ['resume', 'Fast resume'],
  ['phone', 'Phone access'],
  ['vast', 'vast.ai machines'],
  ['look', 'Appearance'],
  ['keys', 'Keyboard shortcuts'],
  ['about', 'About']
] as const
type SectionId = (typeof SECTIONS)[number][0]

function Card({ id, title, description, children }: { id: SectionId; title: string; description?: string; children: ReactNode }) {
  return (
    <section id={`settings-${id}`} aria-labelledby={`settings-${id}-title`} className="scroll-mt-4 rounded-xl border border-border bg-panel p-5">
      <h2 id={`settings-${id}-title`} className="font-[family-name:var(--font-display)] text-sm font-semibold">
        {title}
      </h2>
      {description && <p className="mt-0.5 text-xs text-muted">{description}</p>}
      <div className="mt-4 space-y-4">{children}</div>
    </section>
  )
}

/** Text input that saves on blur/Enter instead of on every keystroke. */
function PathInput({ value, placeholder, onCommit }: { value: string; placeholder?: string; onCommit: (v: string) => void }) {
  const [draft, setDraft] = useState(value)
  useEffect(() => {
    setDraft(value)
  }, [value])
  return (
    <Input
      className="font-mono text-xs"
      value={draft}
      placeholder={placeholder}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => draft !== value && onCommit(draft.trim())}
      onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
    />
  )
}

export function SettingsPage() {
  const settings = useApp((s) => s.settings)
  const engine = useApp((s) => s.engine)
  const checking = useApp((s) => s.engineChecking)
  const info = useApp((s) => s.info)
  const update = useApp((s) => s.updateSettings)
  const refreshEngine = useApp((s) => s.refreshEngine)
  const [loadDefaults, setLoadDefaults] = useState<LoadConfig | null>(settings?.defaultLoadConfig ?? null)
  const [thinking, setThinking] = useState<Partial<SamplingParams>>({})
  // The default load settings save themselves a moment after the last change, like every other setting here.
  const pendingLoad = useRef<LoadConfig | null>(null)
  const loadTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const flushLoad = (): void => {
    clearTimeout(loadTimer.current)
    const c = pendingLoad.current
    pendingLoad.current = null
    if (c) void useApp.getState().updateSettings({ defaultLoadConfig: c })
  }
  const changeLoad = (c: LoadConfig): void => {
    setLoadDefaults(c)
    pendingLoad.current = c
    clearTimeout(loadTimer.current)
    loadTimer.current = setTimeout(flushLoad, 500)
  }
  // Leaving the page saves what is still waiting.
  useEffect(() => () => flushLoad(), [])
  usePageTarget('settings', (t) => t.view === 'engine' && document.getElementById('settings-engine')?.scrollIntoView({ block: 'start' }))

  if (!settings) return null

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-5 px-6 py-8">
        <div className="space-y-2">
          <h1 className="font-[family-name:var(--font-display)] text-lg font-semibold">Settings</h1>
          <p className="text-xs text-muted">Changes are saved as you make them.</p>
          <nav aria-label="On this page" className="flex flex-wrap gap-1.5">
            {SECTIONS.map(([id, title]) => (
              <button
                key={id}
                type="button"
                onClick={() => document.getElementById(`settings-${id}`)?.scrollIntoView({ block: 'start' })}
                className="h-7 rounded-full border border-border px-2.5 text-xs text-muted hover:border-border-strong hover:bg-hover hover:text-text"
              >
                {title}
              </button>
            ))}
          </nav>
        </div>

        <Card id="engine" title="Engine" description="RulZ LLM Suite runs models with your own llama.cpp build (llama-server).">
          <Field label="llama.cpp folder" hint="Folder containing llama-server.exe. Empty = auto-detect.">
            <div className="flex gap-2">
              <PathInput
                value={settings.enginePath}
                placeholder={engine?.exePath ?? 'C:\\coding\\llama.cpp\\build-cuda\\bin\\Release'}
                onCommit={(v) => void update({ enginePath: v })}
              />
              <Button
                onClick={async () => {
                  const dir = await invoke('dialog:pickFolder', { title: 'Folder containing llama-server.exe' })
                  if (dir) await update({ enginePath: dir })
                }}
              >
                <FolderSearch size={14} /> Browse
              </Button>
              <Button onClick={() => void refreshEngine()} disabled={checking}>
                <RefreshCw size={14} className={checking ? 'animate-spin' : undefined} /> Test
              </Button>
            </div>
          </Field>
          {engine && (
            <div className={`rounded-lg border p-3 text-xs ${engine.ok ? 'border-ok/30 bg-ok/5' : 'border-danger-border bg-danger-bg'}`}>
              <div className="flex items-center gap-2 font-medium">
                {engine.ok ? <CircleCheck size={14} className="text-ok" /> : <CircleAlert size={14} className="text-danger-text" />}
                {engine.ok ? `llama-server ${engine.version ?? ''}` : 'llama-server not available'}
              </div>
              {engine.exePath && <div className="mt-1 font-mono text-[11px] break-all text-muted">{engine.exePath}</div>}
              {engine.error && <pre className="mt-2 font-mono text-[11px] whitespace-pre-wrap text-danger-text">{engine.error}</pre>}
              {engine.ok && (
                <div className="mt-2 space-y-0.5">
                  {engine.devices.length === 0 && <div className="text-warn-text">No GPU devices reported, so models will run on the CPU.</div>}
                  {engine.devices.map((d, i) => (
                    <div key={d.id} className="text-muted">
                      GPU{i} ({d.id}): {d.name} — {d.freeMiB?.toLocaleString()} / {d.totalMiB?.toLocaleString()} MiB free
                    </div>
                  ))}
                </div>
              )}
              {!engine.ok && (
                <div className="mt-2 text-muted">
                  Looked in: <span className="font-mono text-[11px]">{engine.searched.join(' · ')}</span>
                </div>
              )}
            </div>
          )}
          <EngineUpdateSection />
          {info?.decensorDir && (
            <div className="mt-3 flex items-center gap-2 text-xs text-muted">
              Decensor maps: <span className="font-mono">{info.decensorDir}</span>
              <Button size="sm" variant="ghost" onClick={() => void invoke('shell:openPath', info.decensorDir!)}>
                <FolderOpen size={12} /> Open folder
              </Button>
            </div>
          )}
        </Card>

        <Card id="models" title="Models" description="Folder scanned (recursively) for .gguf files. Changes are picked up automatically.">
          <Field label="Models folder">
            <div className="flex gap-2">
              <PathInput value={settings.modelsDir} onCommit={(v) => v && void update({ modelsDir: v })} />
              <Button
                onClick={async () => {
                  const dir = await invoke('dialog:pickFolder', { title: 'Choose your models folder', defaultPath: settings.modelsDir })
                  if (dir) await update({ modelsDir: dir })
                }}
              >
                <FolderSearch size={14} /> Browse
              </Button>
            </div>
          </Field>
          <Field inline label="Unload the previous model when loading another" hint="Turn off to keep several models loaded at once">
            <Switch checked={settings.unloadPreviousOnLoad} onCheckedChange={(v) => void update({ unloadPreviousOnLoad: v })} />
          </Field>
          <Field inline label="Check for model updates once a day" hint="Compares your models with their Hugging Face repositories, which tells Hugging Face which ones you have. My Models also has Check for updates.">
            <Switch checked={settings.checkModelUpdates} onCheckedChange={(v) => void update({ checkModelUpdates: v })} />
          </Field>
        </Card>

        <Card id="load" title="Default load settings" description="Used when a model has no load settings of its own. A model's own settings are set in the model picker (Ctrl+L) or on My Models.">
          {loadDefaults && <LoadSettingsForm model={null} config={loadDefaults} onChange={changeLoad} />}
        </Card>

        <Card id="chats" title="New chats" description="Starting values for new conversations.">
          <Field label="Default system prompt">
            <Textarea
              rows={4}
              defaultValue={settings.defaultSystemPrompt}
              onBlur={(e) => e.target.value !== settings.defaultSystemPrompt && void update({ defaultSystemPrompt: e.target.value })}
            />
          </Field>
          <div className="grid grid-cols-2 gap-4">
            <NumberSetting label="Temperature" value={settings.defaultSampling.temperature} step={0.05} onChange={(v) => void update({ defaultSampling: withSampling(settings.defaultSampling, 'temperature', v) })} />
            <NumberSetting label="Top P" value={settings.defaultSampling.topP} step={0.01} onChange={(v) => void update({ defaultSampling: withSampling(settings.defaultSampling, 'topP', v) })} />
            <NumberSetting label="Top K" value={settings.defaultSampling.topK} step={1} onChange={(v) => void update({ defaultSampling: withSampling(settings.defaultSampling, 'topK', Math.round(v)) })} />
            <NumberSetting label="Min P" value={settings.defaultSampling.minP} step={0.01} onChange={(v) => void update({ defaultSampling: withSampling(settings.defaultSampling, 'minP', v) })} />
            <NumberSetting label="Repeat penalty" value={settings.defaultSampling.repeatPenalty} step={0.01} onChange={(v) => void update({ defaultSampling: withSampling(settings.defaultSampling, 'repeatPenalty', v) })} />
          </div>
          <VarietyFields
            sampling={{ ...settings.defaultSampling, ...thinking }}
            onChange={(key, v) => {
              setThinking((t) => ({ ...t, [key]: v }))
              void update({ defaultSampling: { ...useApp.getState().settings!.defaultSampling, ...thinking, [key]: v } })
            }}
          />
          <ThinkingFields
            sampling={{ ...settings.defaultSampling, ...thinking }}
            onChange={(key, v) => {
              // Saving is async, so typed values are kept locally to stay responsive.
              setThinking((t) => ({ ...t, [key]: v }))
              void update({ defaultSampling: { ...useApp.getState().settings!.defaultSampling, ...thinking, [key]: v } })
            }}
          />
          <Field inline label="Expand reasoning blocks by default">
            <Switch checked={settings.expandThinking} onCheckedChange={(v) => void update({ expandThinking: v })} />
          </Field>
          <Field inline label="Keep reasoning open after the answer" hint="The reasoning stays open once the reply starts; you can still fold it away">
            <Switch checked={settings.keepThinkingOpen} onCheckedChange={(v) => void update({ keepThinkingOpen: v })} />
          </Field>
        </Card>

        <Card id="web" title="Web tools" description="Built-in tools that let a model search the web and read pages, for chats with tools on.">
          <WebToolsSection />
        </Card>

        <Card id="python" title="Python tool" description="A built-in tool that lets a model run Python in a sandbox, for chats with tools on.">
          <PythonToolSection />
        </Card>

        <Card id="documents" title="Document folders" description="Folders of notes, PDFs, Office files and code that chats can draw on: tick them in a chat's side panel, and each message gets their most relevant parts.">
          <RagSection />
        </Card>

        <Card id="voice" title="Voice" description="Dictate into the chat box and have replies read aloud, on this PC.">
          <VoiceSection />
        </Card>

        <Card id="writing" title="Writing" description="Folder that holds your novel projects, one folder per project. They are plain Markdown files you can also edit in other apps.">
          <Field label="Projects folder" hint="Default: Documents\RulZ Novels">
            <div className="flex gap-2">
              <PathInput value={settings.writingRoot} placeholder="Default: Documents\RulZ Novels" onCommit={(v) => void update({ writingRoot: v })} />
              <Button
                onClick={async () => {
                  const dir = await invoke('dialog:pickFolder', { title: 'Choose the folder for your novel projects', defaultPath: settings.writingRoot || undefined })
                  if (dir) await update({ writingRoot: dir })
                }}
              >
                <FolderSearch size={14} /> Change…
              </Button>
              <Button
                onClick={async () => {
                  const root = await invoke('novel:root')
                  await invoke('shell:openPath', root)
                }}
              >
                <FolderOpen size={14} /> Open folder
              </Button>
            </div>
          </Field>
        </Card>

        <Card id="resume"
          title="Fast resume"
          description="When a model on this PC is unloaded or the app closes, llama.cpp saves the chats it has processed to disk. After the next load with the same settings they continue without being read all over again."
        >
          <FastResumeSection />
        </Card>

        <Card id="phone" title="Phone access" description="Write in the Writing mode from the RulZ Writer app on your Android phone. The computer does the work; the phone is the screen.">
          <PhoneAccessSection />
        </Card>

        <Card id="vast" title="vast.ai machines" description="Favorites are listed first when you rent; ignored machines are never offered.">
          <IgnoredMachinesSection />
        </Card>

        <Card id="look" title="Appearance">
          <Field inline label="Theme">
            <Select className="w-36" value={settings.theme} onChange={(e) => void update({ theme: e.target.value as typeof settings.theme, themeChosen: true })}>
              <option value="dark">Dark</option>
              <option value="light">Light</option>
              <option value="system">System</option>
            </Select>
          </Field>
          <Field inline label="Minimize to system tray" hint="Minimizing hides the window to the tray; loaded models and the API server keep running">
            <Switch checked={settings.minimizeToTray} onCheckedChange={(v) => void update({ minimizeToTray: v })} />
          </Field>
          <Field inline label="Close to system tray" hint="The close button hides the window to the tray; use Quit in the tray menu to exit">
            <Switch checked={settings.closeToTray} onCheckedChange={(v) => void update({ closeToTray: v })} />
          </Field>
          <Field inline label="Notify when a long job ends" hint="A Windows notification when a benchmark, dataset, practice run, download or build finishes or fails while you are in another app">
            <Switch checked={settings.notifyWhenDone} onCheckedChange={(v) => void update({ notifyWhenDone: v })} />
          </Field>
        </Card>

        <Card id="keys" title="Keyboard shortcuts">
          <div className="grid grid-cols-[180px_1fr] gap-y-2 text-[13px]">
            {SHORTCUTS.map(([k, v]) => (
              <div key={k} className="contents">
                <div>
                  <Kbd>{k}</Kbd>
                </div>
                <div className="text-muted">{v}</div>
              </div>
            ))}
          </div>
        </Card>

        <Card id="about" title="About">
          <div className="space-y-1 text-xs text-muted">
            <div>RulZ LLM Suite {info?.version}</div>
            <div className="flex items-center gap-2">
              Data folder: <span className="font-mono">{info?.userData}</span>
              {info && (
                <Button size="sm" variant="ghost" onClick={() => void invoke('shell:openPath', info.userData)}>
                  <FolderOpen size={12} /> Open
                </Button>
              )}
            </div>
          </div>
        </Card>











      </div>
    </div>
  )
}

function withSampling<K extends keyof SamplingParams>(s: SamplingParams, key: K, value: SamplingParams[K]): SamplingParams {
  return { ...s, [key]: value }
}

function NumberSetting({ label, value, step, onChange }: { label: string; value: number; step: number; onChange: (v: number) => void }) {
  const [draft, setDraft] = useState(String(value))
  useEffect(() => {
    setDraft(String(value))
  }, [value])
  return (
    <Field label={label}>
      <Input
        type="number"
        step={step}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => {
          const n = Number(draft)
          if (draft !== '' && Number.isFinite(n) && n !== value) onChange(n)
          else setDraft(String(value))
        }}
      />
    </Field>
  )
}
