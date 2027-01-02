import { ArrowUp, Check, CodeXml, Copy, Eraser, LoaderCircle, Play, Plus, RefreshCw, Square, Trash2 } from 'lucide-react'
import { memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { isBasalt } from '@shared/basalt'
import { isLocalModel } from '@shared/cloud'
import { MAX_MODEL_RULES, MAX_RULE_PATTERN, type ModelNameRule } from '@shared/modelRules'
import type { ApiRequestLog, ApiServerSettings, ModelEntry } from '@shared/types'
import { BasaltBadge } from '../components/models/BasaltBadge'
import { ConfirmDialog } from '../components/remote/ConfirmDialog'
import { Badge, Button, Field, IconButton, Input, NumberInput, Select, Switch, Tooltip } from '../components/ui'
import { cn, formatDuration, relativeTime } from '../lib/format'
import { useApp } from '../stores/app'
import { useModels } from '../stores/models'
import { useServer } from '../stores/server'

function Card({ title, children, action }: { title: string; children: ReactNode; action?: ReactNode }) {
  return (
    <section className="rounded-xl border border-border bg-panel">
      <div className="flex items-center justify-between border-b border-border px-4 py-2.5">
        <h2 className="text-xs font-semibold text-faint">{title}</h2>
        {action}
      </div>
      <div className="p-4">{children}</div>
    </section>
  )
}

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false)
  return (
    <IconButton
      size="sm"
      label={done ? 'Copied' : 'Copy'}
      onClick={() => {
        void navigator.clipboard.writeText(text)
        setDone(true)
        setTimeout(() => setDone(false), 1200)
      }}
    >
      {done ? <Check size={13} /> : <Copy size={13} />}
    </IconButton>
  )
}

export function Snippet({ title, code }: { title: string; code: string }) {
  return (
    <div className="overflow-hidden rounded-lg border border-border bg-code">
      <div className="flex items-center justify-between border-b border-border px-3 py-1 text-[11px] text-faint">
        {title}
        <CopyButton text={code} />
      </div>
      {/* Reached with Tab, so that the arrow keys can scroll a long line. */}
      <pre tabIndex={0} role="region" aria-label={title} className="overflow-x-auto p-3 font-mono text-[11.5px] leading-relaxed focus-visible:outline-offset-[-2px]">{code}</pre>
    </div>
  )
}

/** Text field that saves on blur or Enter, so a save in flight can't drop characters being typed. */
function DraftInput({ value, placeholder, onCommit, label, maxLength }: { value: string; placeholder?: string; onCommit: (v: string) => void; /** For screen readers, outside a Field. */ label?: string; maxLength?: number }) {
  // null while not editing: the field then shows `value`, so a generated key appears at once.
  const [draft, setDraft] = useState<string | null>(null)
  const commit = (): void => {
    if (draft === null) return
    setDraft(null)
    if (draft.trim() !== value) onCommit(draft.trim())
  }
  return (
    <Input
      className="font-mono text-xs"
      value={draft ?? value}
      placeholder={placeholder}
      aria-label={label}
      maxLength={maxLength}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') commit()
      }}
    />
  )
}

/** The models a rule may use: files on this PC. `selected` is listed as missing when it is not one of them. */
function RuleModelOptions({ models, selected }: { models: ModelEntry[]; selected: string }) {
  const local = models.filter(isLocalModel)
  return (
    <>
      {selected && !local.some((m) => m.id === selected) && <option value={selected}>{selected} (missing)</option>}
      {local.map((m) => (
        <option key={m.id} value={m.id}>
          {m.name}
        </option>
      ))}
    </>
  )
}

function ModelRulesCard({ rules, models }: { rules: ModelNameRule[]; models: ModelEntry[] }) {
  const [pattern, setPattern] = useState('')
  const [modelId, setModelId] = useState('')
  // From the settings of this moment: leaving a name field saves it just before the click that caused it is handled.
  const edit = (change: (now: ModelNameRule[]) => ModelNameRule[]): void => {
    const { settings, updateSettings } = useApp.getState()
    if (settings) void updateSettings({ apiServer: { ...settings.apiServer, modelMap: change(settings.apiServer.modelMap ?? []) } })
  }
  const patch = (index: number, change: Partial<ModelNameRule>): void => edit((now) => now.map((r, i) => (i === index ? { ...r, ...change } : r)))
  const full = rules.length >= MAX_MODEL_RULES
  const ready = !!pattern.trim() && !!modelId && !full
  const add = (): void => {
    if (!ready) return
    edit((now) => [...now, { pattern: pattern.trim(), modelId }])
    setPattern('')
    setModelId('')
  }
  return (
    <Card title="Model rules">
      <div className="space-y-3">
        <div className="space-y-1.5 text-xs text-muted">
          <p>
            Choose which of your models answers a name that programs ask for, for example <span className="font-mono text-text">claude-haiku*</span>. <span className="font-mono text-text">*</span> stands for any text. A model&apos;s own exact name always comes first, then
            these rules from top to bottom. A rule can only use a model on this PC, and loads it when needed.
          </p>
          <p>
            With <span className="text-text">Only if already loaded</span> on, a rule is skipped while its model isn&apos;t loaded. The name then gets the usual answer, which can come from a model loaded on a rental. Programs can prevent that by sending{' '}
            <span className="font-mono text-text">X-RulZ-Rental: deny</span>.
          </p>
          <p>
            With <span className="text-text">Unload the previous model when loading another</span> on (Settings page), switching between names reloads a model each time, and an idle main model is still unloaded. A model that is in use or reserved is never
            unloaded for a rule: the request is refused instead.
          </p>
          <p>
            An embedding model may need <span className="font-mono text-text">--embeddings</span> in the extra arguments of its load settings.
          </p>
        </div>
        {rules.length > 0 && (
          <ol className="space-y-2">
            {rules.map((r, i) => (
              <li key={i} className="space-y-2 rounded-lg border border-border p-3">
                <div className="flex items-center gap-1.5">
                  <div className="min-w-0 flex-1">
                    <DraftInput label={`Rule ${i + 1}: requested name`} maxLength={MAX_RULE_PATTERN} value={r.pattern} onCommit={(v) => v && patch(i, { pattern: v })} />
                  </div>
                  <Select className="min-w-0 flex-1" aria-label={`Rule ${i + 1}: model`} value={r.modelId} onChange={(e) => patch(i, { modelId: e.target.value })}>
                    <RuleModelOptions models={models} selected={r.modelId} />
                  </Select>
                  <IconButton label={`Move rule ${i + 1} up`} disabled={i === 0} onClick={() => edit((now) => [...now.slice(0, i - 1), now[i], now[i - 1], ...now.slice(i + 1)])}>
                    <ArrowUp size={14} />
                  </IconButton>
                  <IconButton label={`Remove rule ${i + 1}`} onClick={() => edit((now) => now.filter((_, j) => j !== i))}>
                    <Trash2 size={14} />
                  </IconButton>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
                  <Select
                    className="w-64"
                    aria-label={`Rule ${i + 1}: load settings`}
                    value={r.mode ?? ''}
                    onChange={(e) => patch(i, { mode: (e.target.value || undefined) as ModelNameRule['mode'] })}
                  >
                    <option value="">Default load settings</option>
                    <option value="coding">Coding settings</option>
                    <option value="re">Reverse engineering settings</option>
                  </Select>
                  <div className="flex items-center gap-2 text-xs text-muted">
                    <span aria-hidden>Only if already loaded</span>
                    <Switch aria-label={`Rule ${i + 1}: only if already loaded`} checked={r.onlyIfLoaded === true} onCheckedChange={(v) => patch(i, { onlyIfLoaded: v })} />
                  </div>
                </div>
              </li>
            ))}
          </ol>
        )}
        <div className="flex items-center gap-1.5">
          <Input
            className="min-w-0 flex-1 font-mono text-xs"
            aria-label="New rule: requested name"
            placeholder="claude-haiku*"
            maxLength={MAX_RULE_PATTERN}
            value={pattern}
            onChange={(e) => setPattern(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') add()
            }}
          />
          <Select className="min-w-0 flex-1" aria-label="New rule: model" value={modelId} onChange={(e) => setModelId(e.target.value)}>
            <option value="">Choose a model</option>
            <RuleModelOptions models={models} selected={modelId} />
          </Select>
          <Button disabled={!ready} onClick={add}>
            <Plus size={13} /> Add rule
          </Button>
        </div>
        {full && <div className="text-[11px] text-faint">{MAX_MODEL_RULES} rules is the most there can be.</div>}
      </div>
    </Card>
  )
}

function newApiKey(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(24))
  return 'rulz-' + Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

export function DeveloperPage() {
  const settings = useApp((s) => s.settings)
  const update = useApp((s) => s.updateSettings)
  const models = useModels((s) => s.models)
  const instances = useModels((s) => s.instances)
  const status = useServer((s) => s.status)
  const busy = useServer((s) => s.busy)
  const { start, stop } = useServer.getState()
  const [replaceKey, setReplaceKey] = useState(false)
  const [draftPort, setDraftPort] = useState<number | null>(settings?.apiServer.port ?? 1234)

  useEffect(() => {
    setDraftPort(settings?.apiServer.port ?? 1234)
  }, [settings?.apiServer.port])
  if (!settings || !status) return null

  const s = settings.apiServer
  const set = <K extends keyof ApiServerSettings>(key: K, value: ApiServerSettings[K]): void => {
    void update({ apiServer: { ...s, [key]: value } })
  }
  const running = status.running
  const base = `http://${s.bind === 'lan' ? 'localhost' : '127.0.0.1'}:${status.running ? status.port : s.port}`
  const exampleModel = (() => {
    // Examples never name an OpenRouter model: copying one must not spend money.
    const loaded = instances.find((i) => i.status === 'ready' && !i.cloud)
    const m = models.find((x) => x.id === (loaded?.modelId ?? s.defaultModelId)) ?? models.find((x) => !x.cloud)
    return m?.name ?? 'your-model'
  })()
  const auth = s.apiKey ? ` \\\n  -H "Authorization: Bearer ${s.apiKey}"` : ''
  const curlOpenAI = `curl ${base}/v1/chat/completions \\\n  -H "Content-Type: application/json"${auth} \\\n  -d '{"model":"${exampleModel}","messages":[{"role":"user","content":"Hello!"}],"stream":true}'`
  const curlAnthropic = `curl ${base}/v1/messages \\\n  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01"${s.apiKey ? ` \\\n  -H "x-api-key: ${s.apiKey}"` : ''} \\\n  -d '{"model":"${exampleModel}","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'`
  const python = `from openai import OpenAI\nclient = OpenAI(base_url="${base}/v1", api_key="${s.apiKey || 'not-needed'}")\nr = client.chat.completions.create(model="${exampleModel}", messages=[{"role": "user", "content": "Hello!"}])\nprint(r.choices[0].message.content)`

  const serverLoaded = new Set(status.jitInstances.map((j) => j.instanceId))

  return (
    <div className="flex h-full">
      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-6 py-5">
        <div className="flex items-center gap-3">
          <div className="min-w-0 flex-1">
            <h1 className="font-[family-name:var(--font-display)] text-base font-semibold">Developer</h1>
            <div className="text-xs text-muted">
              A local OpenAI- and Anthropic-compatible API in front of your models, for RulZ Coding Agent and other programs.
            </div>
          </div>
          <div className="flex items-center gap-2" role="status">
            <span aria-hidden className={cn('size-2 rounded-full', running ? 'bg-ok' : 'bg-faint/50')} />
            <span className="text-sm">
              {running ? (
                <>
                  Running at <span className="font-mono">{status.host}:{status.port}</span>
                </>
              ) : (
                'Stopped'
              )}
            </span>
          </div>
          <Button variant={running ? 'secondary' : 'primary'} disabled={busy} onClick={() => void (running ? stop() : start())}>
            {busy ? <LoaderCircle size={14} className="animate-spin" /> : running ? <Square size={13} /> : <Play size={13} />}
            {running ? 'Stop server' : 'Start server'}
          </Button>
        </div>
        {status.error && (
          <div role="alert" className="rounded-md border border-danger-border bg-danger-bg px-3 py-2 text-xs text-danger-text">
            {status.error}
          </div>
        )}
        <div className="flex items-start gap-2 rounded-lg border border-border bg-panel px-4 py-3 text-xs text-muted">
          <CodeXml size={15} aria-hidden className="mt-px shrink-0" />
          <p className="min-w-0 flex-1">
            RulZ Coding Agent uses each model&apos;s <span className="text-text">Coding</span> settings: open a model on{' '}
            <button type="button" className="text-link underline decoration-link/35 hover:decoration-link" onClick={() => useApp.getState().setPage('models')}>
              My Models
            </button>{' '}
            and choose <span className="text-text">Settings for: Coding</span> to give it its own load settings, sampling and system prompt.
          </p>
        </div>

        <Card title="Server settings">
          <div className="space-y-1">
            <Field inline label="Start the server when the app starts">
              <Switch checked={s.autoStart} onCheckedChange={(v) => set('autoStart', v)} />
            </Field>
            <Field inline label="Port" hint={running ? 'Applying restarts the server' : 'LM Studio also uses 1234'}>
              <NumberInput
                className="w-24"
                value={draftPort}
                min={1}
                max={65535}
                onChange={setDraftPort}
              />
            </Field>
            {draftPort !== null && draftPort !== s.port && (
              <div className="flex justify-end">
                <Button size="sm" onClick={() => set('port', Math.max(1, Math.min(65535, Math.round(draftPort))))}>
                  Apply port
                </Button>
              </div>
            )}
            <Field inline label="Reachable from" hint={s.bind === 'lan' ? 'Other devices on your network can use it; set an API key' : 'Only programs on this computer can use it'}>
              <Select className="w-44" value={s.bind} onChange={(e) => set('bind', e.target.value as 'localhost' | 'lan')}>
                <option value="localhost">This computer only</option>
                <option value="lan">Local network</option>
              </Select>
            </Field>
            <Field label="API key" hint="Empty = no authentication. Sent as Authorization: Bearer or x-api-key.">
              <div className="flex gap-1.5">
                <DraftInput value={s.apiKey} placeholder="None" onCommit={(v) => set('apiKey', v)} />
                <Button onClick={() => (s.apiKey ? setReplaceKey(true) : set('apiKey', newApiKey()))}>
                  <RefreshCw size={13} /> Generate
                </Button>
              </div>
            </Field>
            <ConfirmDialog
              open={replaceKey}
              title="Replace the API key?"
              lines={['Programs that use the current key stop working until you give them the new one.', 'The current key cannot be brought back.']}
              confirmLabel="Replace key"
              variant="danger"
              onCancel={() => setReplaceKey(false)}
              onConfirm={() => {
                setReplaceKey(false)
                set('apiKey', newApiKey())
              }}
            />
            <Field inline label="Allow browser apps (CORS)" hint="Lets web pages on any origin call the API">
              <Switch checked={s.cors} onCheckedChange={(v) => set('cors', v)} />
            </Field>
          </div>
        </Card>

        <Card title="Model loading">
          <div className="space-y-1">
            <Field inline label="Load models on request" hint="A request for a model that isn't loaded loads it with the model's saved settings">
              <Badge tone="ok">Always on</Badge>
            </Field>
            <Field inline label="Unload after idle (minutes)" hint="Applies to models the server loaded itself; 0 = never">
              <NumberInput
                className="w-24"
                value={s.idleUnloadMinutes}
                min={0}
                onChange={(v) => v !== null && v >= 0 && set('idleUnloadMinutes', Math.round(v))}
              />
            </Field>
            <Field
              inline
              label="Let the API server unload idle models to make room"
              hint="When a requested model won't fit in GPU memory, unload the least recently used idle models on this PC first. Off: the request is refused with model_wont_fit and nothing is unloaded"
            >
              <Switch checked={s.autoUnloadIdle === true} onCheckedChange={(v) => set('autoUnloadIdle', v)} />
            </Field>
            <Field
              inline
              label="Leave room for the answer"
              hint="A model that thinks can use a reply's whole token limit for thinking and never answer. On: thinking stops while a quarter of the limit (at least 512 tokens, at most half) is left for the answer. A request that sets a smaller thinking budget itself keeps it. Basalt models always keep this room, whatever is chosen here"
            >
              <Switch checked={s.answerRoom !== false} onCheckedChange={(v) => set('answerRoom', v)} />
            </Field>
            <Field
              inline
              label="Answer any model name"
              hint="A request for a model you don't have (like Claude Code asking for a Claude model) gets the loaded model, or the default model below, instead of an error. Model rules come first"
            >
              <Switch checked={s.unknownModelFallback} onCheckedChange={(v) => set('unknownModelFallback', v)} />
            </Field>
            <Field label="Default model" hint="Used when a request names no model, or one you don't have, and no single model is loaded">
              <Select value={s.defaultModelId} onChange={(e) => set('defaultModelId', e.target.value)}>
                <option value="">None (use the loaded model)</option>
                {models.filter((m) => !m.cloud).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </Select>
            </Field>
            {instances.length > 0 && (
              <div className="pt-2">
                <div className="mb-1.5 text-[11px] text-faint">Loaded now</div>
                <div className="space-y-1">
                  {instances.map((i) => {
                    const jit = status.jitInstances.find((j) => j.instanceId === i.instanceId)
                    return (
                      <div key={i.instanceId} className="flex items-center gap-2 text-xs">
                        <span className="truncate font-medium">{i.modelName}</span>
                        {isBasalt(i) && <BasaltBadge />}
                        <Badge tone={i.status === 'ready' ? 'ok' : 'accent'}>{i.status === 'ready' ? 'Ready' : i.status === 'loading' ? 'Loading' : 'Stopping'}</Badge>
                        {serverLoaded.has(i.instanceId) ? (
                          <Tooltip content="Loaded by an API request; unloads when idle">
                            <Badge tone="accent">Server</Badge>
                          </Tooltip>
                        ) : (
                          <Tooltip content="Loaded from the app; stays loaded">
                            <Badge>App</Badge>
                          </Tooltip>
                        )}
                        {jit && <span className="text-faint">used {relativeTime(jit.lastUsedAt)}</span>}
                      </div>
                    )
                  })}
                </div>
              </div>
            )}
          </div>
        </Card>

        <ModelRulesCard rules={s.modelMap ?? []} models={models} />

        <Card title="Examples">
          <div className="space-y-3">
            <Snippet title="curl · OpenAI chat completions (streaming)" code={curlOpenAI} />
            <Snippet title="curl · Anthropic messages" code={curlAnthropic} />
            <Snippet title="Python · openai package" code={python} />
            <div className="text-[11px] text-faint">
              Endpoints: /v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings, /v1/responses, /v1/messages, plus llama.cpp's /tokenize, /detokenize,
              /apply-template and /props. The model id is the name shown in My Models.
              {models.some(isBasalt) && ' A Basalt model answers all of them except /v1/embeddings.'}
            </div>
          </div>
        </Card>
      </div>

      <RequestLog />
    </div>
  )
}

/** One request of the log. Only the ones that changed are drawn again: the log is kept at 300 and changes with every request. */
const RequestRow = memo(function RequestRow({ e, clock, open, onPick }: { e: ApiRequestLog; clock: Intl.DateTimeFormat; open: boolean; onPick: (id: string) => void }) {
  return (
    <button
      aria-expanded={open}
      aria-controls="request-detail"
      onClick={() => onPick(e.id)}
      className={cn('flex w-full items-center gap-2 border-b border-border/60 px-3 py-1.5 text-left hover:bg-hover/50', open && 'bg-hover')}
    >
      <span className="w-14 shrink-0 text-faint">{clock.format(e.at)}</span>
      <span
        className={cn(
          'w-8 shrink-0',
          e.phase !== 'done' ? 'text-accent-text' : (e.status ?? 0) >= 400 ? 'text-danger-text' : 'text-ok'
        )}
      >
        {e.phase === 'loading' ? 'load' : e.phase === 'running' ? '…' : e.status}
      </span>
      <span className="min-w-0 flex-1 truncate">
        {e.method} {e.path}
        {e.model && <span className="text-faint"> · {e.model}</span>}
      </span>
      <span className="shrink-0 text-faint">
        {e.completionTokens !== undefined && `${e.completionTokens} tok `}
        {e.tokensPerSecond !== undefined && `${e.tokensPerSecond.toFixed(1)}/s `}
        {e.durationMs !== undefined && formatDuration(e.durationMs)}
      </span>
    </button>
  )
})

/** The only part of the page that follows the log. */
function RequestLog() {
  const log = useServer((s) => s.log)
  const bottom = useRef<HTMLDivElement>(null)
  // Follows new requests only while the end is in view, so older ones can be read.
  const stick = useRef(true)
  const [selected, setSelected] = useState<string | null>(null)
  const pick = useCallback((id: string) => setSelected((cur) => (cur === id ? null : id)), [])
  // toLocaleTimeString makes a new formatter for each call, which was most of the time a row took.
  const clock = useMemo(() => new Intl.DateTimeFormat([], { hour: 'numeric', minute: 'numeric', second: 'numeric', hour12: false }), [])
  // Keyed on the newest entry: the log is capped, so its length stops changing once it is full.
  // Block body: scrollIntoView returns a Promise in current Chromium, which React would treat as a cleanup.
  const newest = log.at(-1)?.id
  useEffect(() => {
    // Cleared: an empty list is at its end, and no scroll event says so.
    if (newest === undefined) stick.current = true
    if (stick.current) bottom.current?.scrollIntoView({ block: 'end' })
  }, [newest])
  const sel = log.find((e) => e.id === selected)
  return (
    <aside className="flex w-[440px] shrink-0 flex-col border-l border-border bg-panel">
      <div className="flex items-center gap-2 border-b border-border px-4 py-3">
        <span className="text-sm font-medium">Requests</span>
        <span className="text-xs text-faint">{log.length}</span>
        <div className="flex-1" />
        <IconButton size="sm" label="Clear" onClick={() => void useServer.getState().clearLog()}>
          <Eraser size={14} />
        </IconButton>
      </div>
      <div
        className="min-h-0 flex-1 overflow-y-auto font-mono text-[11px]"
        onScroll={(e) => {
          const el = e.currentTarget
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40
        }}
      >
        {log.length === 0 && <div className="p-4 text-faint">No requests yet.</div>}
        {log.map((e) => (
          <RequestRow key={e.id} e={e} clock={clock} open={selected === e.id} onPick={pick} />
        ))}
        <div ref={bottom} />
      </div>
      {sel && (
        <div id="request-detail" className="max-h-56 space-y-1 overflow-y-auto border-t border-border px-4 py-3 text-xs">
          <div>
            <span className="text-faint">Request</span> {sel.method} {sel.path} {sel.stream ? '(stream)' : ''}
          </div>
          {sel.model && (
            <div>
              <span className="text-faint">Model</span> {sel.model}
              {sel.requestedModel && <span className="text-faint"> (asked for {sel.requestedModel})</span>}
            </div>
          )}
          {sel.status !== undefined && (
            <div>
              <span className="text-faint">Status</span> {sel.status} · {formatDuration(sel.durationMs)}
            </div>
          )}
          {sel.promptTokens !== undefined && (
            <div>
              <span className="text-faint">Tokens</span> {sel.promptTokens} prompt
              {sel.cachedTokens ? ` (${sel.cachedTokens} from cache)` : ''} · {sel.completionTokens ?? 0} completion
              {sel.tokensPerSecond !== undefined && ` · ${sel.tokensPerSecond.toFixed(1)} tok/s`}
            </div>
          )}
          {sel.draftTokens ? (
            <div>
              <span className="text-faint">Draft</span> {sel.draftAccepted ?? 0} of {sel.draftTokens} drafted tokens accepted ({Math.round(((sel.draftAccepted ?? 0) / sel.draftTokens) * 100)}%)
            </div>
          ) : null}
          {sel.upstreamRequestId && (
            <div>
              <span className="text-faint">Server's id</span> <span className="select-all font-mono">{sel.upstreamRequestId}</span>
            </div>
          )}
          {sel.notes?.length ? (
            <div>
              <span className="text-faint">Before sending</span> {sel.notes.join(' · ')}
            </div>
          ) : null}
          {sel.error && <div className="whitespace-pre-wrap text-danger-text">{sel.error}</div>}
        </div>
      )}
    </aside>
  )
}
