import { ExternalLink, FolderOpen, Plus, RefreshCw, Trash2 } from 'lucide-react'
import type { TournamentFolder } from '@shared/gallery'
import { isThisPcUrl } from '@shared/modelsCheck'
import type { PromptHelperStatus, ServerConfig } from '@shared/types'
import { useEffect, useRef, useState } from 'react'
import { ModelsCheckSection } from '../components/settings/ModelsCheckSection'
import { NotificationsSection } from '../components/settings/NotificationsSection'
import { PhoneAccessSection } from '../components/settings/PhoneAccessSection'
import { Button, Card, Field, Input, NumberInput, PageTitle, Segmented, Select, StatusChip, Switch } from '../components/ui'
import { api } from '../lib/api'
import { formatBytes } from '../lib/modelsCheck'
import { modelOptions } from '../lib/promptHelper'
import { gpuOptions, serverLabel } from '../lib/create'
import { guard, notifyInfo } from '../lib/notify'
import { useApp } from '../stores/app'
import { useServers } from '../stores/servers'

/** "ComfyUI folder on this PC" of one server on this PC: where RulZ Render reads model files and LoRA headers. What is typed
 *  here wins over the folder of the launcher's profile. Saved when the field is left or Enter is pressed. */
function ComfyFolderField({ server }: { server: ServerConfig }) {
  const saved = useApp((s) => s.settings?.comfyFolders?.[server.id] ?? '')
  const setFolder = useServers((s) => s.setComfyFolder)
  // undefined, not null: no text typed yet / no problem
  const [draft, setDraft] = useState<string | undefined>(undefined)
  const [problem, setProblem] = useState<string | undefined>(undefined)
  const [saving, setSaving] = useState(false)
  const value = draft ?? saved
  // the launcher's own folder, shown while nothing is typed here
  const fromLauncher = !saved && server.source === 'launcher' && server.comfyRoot ? server.comfyRoot : undefined

  const commit = async (): Promise<void> => {
    if (draft === undefined || saving) return
    if (draft.trim() === saved) {
      setDraft(undefined)
      setProblem(undefined)
      return
    }
    setSaving(true)
    const r = await setFolder(server.id, draft)
    setSaving(false)
    if (!r) return
    if (r.saved) {
      setDraft(undefined)
      setProblem(undefined)
    } else setProblem(r.problem ?? 'That folder cannot be used.')
  }

  return (
    <div className="basis-full">
      <Field
        label="ComfyUI folder on this PC"
        hint={
          problem ??
          (fromLauncher
            ? `From RulZ ComfyUI Launcher: ${fromLauncher}. Type a folder here to use another one.`
            : 'Optional. Lets RulZ Render read model files and LoRA headers from disk. Empty: the folder of the launcher\'s profile, if it has one.')
        }
      >
        <Input
          aria-label={`ComfyUI folder for ${server.name}`}
          aria-invalid={problem ? true : undefined}
          placeholder="C:\ai\ComfyUI"
          value={value}
          disabled={saving}
          onChange={(e) => {
            setDraft(e.target.value)
            setProblem(undefined)
          }}
          onBlur={() => void commit()}
          onKeyDown={(e) => {
            if (e.key === 'Enter') void commit()
          }}
        />
      </Field>
    </div>
  )
}

function ServersCard() {
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const add = useServers((s) => s.addManual)
  const remove = useServers((s) => s.removeManual)
  const setEnabled = useServers((s) => s.setEnabled)
  const refresh = useServers((s) => s.refresh)
  const setPage = useApp((s) => s.setPage)
  const [name, setName] = useState('')
  const [url, setUrl] = useState('')
  const [adding, setAdding] = useState(false)
  const [saving, setSaving] = useState(false)
  // set at once, so a second click in the same tick (before the re-render) is ignored
  const addInFlight = useRef(false)
  const goodAddress = /^https?:\/\/\S+$/i.test(url.trim())
  const badAddress = url.trim() !== '' && !goodAddress
  const canAdd = name.trim() !== '' && goodAddress
  // The small Add server button is not there while the two boxes are: once it is back, it takes over their focus.
  const addButton = useRef<HTMLButtonElement>(null)
  const wasAdding = useRef(false)
  useEffect(() => {
    if (wasAdding.current && !adding) addButton.current?.focus()
    wasAdding.current = adding
  }, [adding])

  return (
    <Card
      title="Servers"
      description="RulZ Render never starts or stops a server. Use RulZ ComfyUI Launcher for that."
      actions={
        <Button size="sm" onClick={() => void refresh()}>
          <RefreshCw size={14} />
          Check now
        </Button>
      }
    >
      <ul className="space-y-2">
        {servers.map((s) => {
          const st = statuses.find((t) => t.id === s.id)
          return (
            <li key={s.id} className="flex flex-wrap items-center gap-3 rounded-lg border border-border bg-panel-2 p-3">
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[13px] font-medium">{serverLabel(s, st)}</span>
                  <span className="text-xs text-faint">{s.source === 'launcher' ? 'From ComfyUI Launcher' : s.source === 'rental' ? 'Rented on vast.ai' : 'Added by hand'}</span>
                </div>
                {s.source !== 'rental' && <div className="text-xs text-faint">{s.url}</div>}
              </div>
              <StatusChip tone={st?.online ? 'ok' : 'danger'} label={st?.online ? 'Online' : 'Offline'} />
              {s.source === 'rental' ? (
                // a rented card is stopped or destroyed on the Rental page, not switched off here
                <Button size="sm" onClick={() => setPage('rental')}>
                  Open the Rental page
                </Button>
              ) : (
                <>
                  <Switch label={`Use ${s.name}`} checked={s.enabled} onCheckedChange={(v) => void setEnabled(s.id, v)} />
                  <Button size="sm" onClick={() => void guard(() => api().servers.openPage(s.id))}>
                    <ExternalLink size={14} />
                    Open page
                  </Button>
                </>
              )}
              {s.source === 'manual' && (
                <Button
                  size="sm"
                  variant="danger"
                  onClick={() => {
                    void remove(s.id)
                    // this button goes away with its server
                    addButton.current?.focus()
                  }}
                >
                  <Trash2 size={14} />
                  Remove
                </Button>
              )}
              {s.source !== 'rental' && isThisPcUrl(s.url) && <ComfyFolderField server={s} />}
            </li>
          )
        })}
        {servers.length === 0 && <li className="text-[13px] text-muted">No servers yet. Start one in RulZ ComfyUI Launcher or add one below.</li>}
      </ul>
      {adding ? (
        <div className="mt-4 flex flex-wrap items-end gap-3">
          <Field label="Name">
            <Input autoFocus aria-label="Server name" placeholder="Studio PC (:8188)" value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label="Address">
            <Input
              aria-label="Server address"
              aria-describedby={badAddress ? 'server-address-hint' : undefined}
              placeholder="http://127.0.0.1:8188"
              value={url} onChange={(e) => setUrl(e.target.value)} />
          </Field>
          <Button
            disabled={!canAdd || saving}
            onClick={async () => {
              if (addInFlight.current) return
              addInFlight.current = true
              setSaving(true)
              try {
                if (await add(name.trim(), url.trim().replace(/\/+$/, ''))) {
                  setName('')
                  setUrl('')
                  setAdding(false)
                }
              } finally {
                addInFlight.current = false
                setSaving(false)
              }
            }}
          >
            Add server
          </Button>
          <Button variant="ghost" onClick={() => setAdding(false)}>
            Cancel
          </Button>
          {badAddress && (
            <p id="server-address-hint" className="w-full text-xs text-warn-text">
              Use an address like http://127.0.0.1:8188
            </p>
          )}
        </div>
      ) : (
        <Button ref={addButton} className="mt-4" size="sm" onClick={() => setAdding(true)}>
          <Plus size={14} />
          Add server
        </Button>
      )}
    </Card>
  )
}

/** How much the copies sent to Image Tournament take. `info` is undefined while counting, false when that failed. */
export function TournamentCopiesRow({ info, onOpen }: { info: TournamentFolder | false | undefined; onOpen: () => void }) {
  const size = info ? `${info.files} ${info.files === 1 ? 'file' : 'files'}, ${info.bytes > 0 ? formatBytes(info.bytes) : '0 MiB'}` : info === false ? 'size not known' : 'counting'
  return (
    <div className="mt-4 space-y-1">
      <div className="flex flex-wrap items-center gap-3">
        <span className="min-w-0 flex-1 text-[13px] tabular-nums" title={info ? info.path : undefined}>
          Copies for Image Tournament: {size}
        </span>
        <Button size="sm" onClick={onOpen}>
          <FolderOpen size={14} />
          Open folder
        </Button>
      </div>
      <p className="text-xs text-faint">
        RulZ Render sends copies so that a tournament cannot move pictures out of your gallery, and never deletes them; clear
        the folder yourself when no tournament needs them.
      </p>
    </div>
  )
}

/** Counted after the page is up, since a large folder takes a while, and again when the library moves. */
function TournamentCopies({ libraryDir }: { libraryDir: string }) {
  // undefined, not null: not counted yet
  const [info, setInfo] = useState<TournamentFolder | false | undefined>(undefined)
  useEffect(() => {
    let stale = false
    setInfo(undefined)
    void guard(() => api().handoff.tournamentFolder()).then((r) => {
      if (!stale) setInfo(r ?? false)
    })
    return () => {
      stale = true
    }
  }, [libraryDir])
  return <TournamentCopiesRow info={info} onOpen={() => void guard(() => api().handoff.openTournamentFolder())} />
}

function LibraryCard() {
  const dir = useApp((s) => s.settings?.libraryDir ?? '')
  const choose = useApp((s) => s.chooseLibraryDir)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<string | null>(null)
  return (
    <Card title="Library folder" description="Every picture and its settings file are kept here.">
      <div className="flex flex-wrap items-center gap-3">
        <code className="min-w-0 flex-1 truncate rounded-lg border border-border bg-code px-3 py-2 font-mono text-xs">{dir}</code>
        <Button onClick={() => void choose()}>
          <FolderOpen size={16} />
          Change
        </Button>
        <Button
          disabled={busy}
          onClick={async () => {
            setBusy(true)
            const res = await guard(() => api().library.rebuildIndex())
            setBusy(false)
            if (res) {
              setResult(`${res.items} pictures indexed${res.skipped.length ? `, ${res.skipped.length} skipped (${res.skipped[0].reason})` : ''}.`)
              notifyInfo('Index rebuilt')
            }
          }}
        >
          <RefreshCw size={16} className={busy ? 'animate-spin' : undefined} />
          Rebuild index
        </Button>
      </div>
      <p className="mt-3 text-xs text-faint">
        Changing the folder does not move your pictures. They stay in the old folder, and choosing it again shows them.
      </p>
      {result && <p className="mt-3 text-[13px] text-muted">{result}</p>}
      <TournamentCopies libraryDir={dir} />
    </Card>
  )
}

function MemoryCard() {
  const margin = useApp((s) => s.settings?.ramMarginGiB ?? 12)
  const patch = useApp((s) => s.patchSettings)
  return (
    <Card title="Memory safety">
      <Field
        label="RAM margin (GiB)"
        hint="RulZ Render only sends a job that makes a server load a model when this much memory stays free on the server's PC after the load."
      >
        <NumberInput ariaLabel="RAM margin in GiB" className="w-28" value={margin} min={0} max={256} step={1} onCommit={(v) => void patch({ ramMarginGiB: v })} />
      </Field>
    </Card>
  )
}

function DefaultsCard() {
  const defaultGpu = useApp((s) => s.settings?.defaultGpu ?? 'both')
  const theme = useApp((s) => s.settings?.theme ?? 'dark')
  const patch = useApp((s) => s.patchSettings)
  const setTheme = useApp((s) => s.setTheme)
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  // the default card is one of the user's own: a rental is a choice per page, never the default
  const options = gpuOptions(servers, statuses, false)
  const value = options.some((o) => o.value === defaultGpu) ? defaultGpu : 'both'
  return (
    <Card title="Defaults and look">
      <div className="space-y-4">
        <Field label="Default card for new batches" hint="Only cards that are running are listed.">
          <Segmented label="Default card" value={value} options={options} onChange={(v) => void patch({ defaultGpu: v })} />
        </Field>
        <Field label="Theme">
          <Segmented
            label="Theme"
            value={theme}
            options={[
              { value: 'dark', label: 'Dark' },
              { value: 'light', label: 'Light' }
            ]}
            onChange={(v) => void setTheme(v)}
          />
        </Field>
      </div>
    </Card>
  )
}

const DEFAULT_HELPER = { url: 'http://127.0.0.1:1234', model: '' }

function PromptHelperCard() {
  const saved = useApp((s) => s.settings?.promptHelper ?? DEFAULT_HELPER)
  const patch = useApp((s) => s.patchSettings)
  const [draft, setDraft] = useState<string | null>(null)
  const [status, setStatus] = useState<PromptHelperStatus | null>(null)
  const [checking, setChecking] = useState(false)
  const ticket = useRef(0)
  const address = draft ?? saved.url
  const valid = /^https?:\/\/[^\s/?#]+(\/[^\s?#]*)?$/i.test(address.trim())

  const refresh = async (): Promise<void> => {
    const mine = ++ticket.current
    setChecking(true)
    const s = await guard(() => api().promptHelper.status())
    if (mine === ticket.current) {
      setStatus(s ?? null)
      setChecking(false)
    }
  }
  // Check once when the page opens and again after the address changes.
  useEffect(() => {
    void refresh()
  }, [saved.url])

  const commitAddress = async (): Promise<void> => {
    if (draft === null) return
    const next = draft.trim()
    if (!/^https?:\/\/[^\s/?#]+(\/[^\s?#]*)?$/i.test(next)) return
    setDraft(null)
    const url = next.replace(/\/+$/, '')
    if (url !== saved.url) await patch({ promptHelper: { url, model: saved.model } })
  }
  const options = modelOptions(status?.models ?? [], saved.model)
  const tone = status ? (status.state === 'running' ? 'ok' : status.state === 'no-model' ? 'warn' : 'danger') : 'idle'
  const label = status ? (status.state === 'running' ? 'Running' : status.state === 'no-model' ? 'No model shared' : 'Not running') : 'Checking'

  return (
    <Card
      title="Prompt helper"
      description="Expand, rewrite and vary prompts with a model in RulZ LLM Suite on this PC. Only the address below is ever asked."
      actions={
        <Button size="sm" disabled={checking} onClick={() => void refresh()}>
          <RefreshCw size={14} className={checking ? 'animate-spin' : undefined} />
          Refresh
        </Button>
      }
    >
      <div className="space-y-4">
        <Field label="LLM Suite address" hint={valid ? undefined : 'Use an address like http://127.0.0.1:1234'}>
          <Input
            aria-label="LLM Suite address"
            value={address}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={() => void commitAddress()}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void commitAddress()
            }}
          />
        </Field>
        <Field label="Model" hint="Empty means the first local model that is loaded. A cloud model is used only if you pick it here.">
          <Select
            aria-label="Prompt helper model"
            value={saved.model}
            onChange={(e) => void patch({ promptHelper: { url: saved.url, model: e.target.value } })}
          >
            <option value="">First local model that is loaded</option>
            {options.map((m) => (
              <option key={m.value} value={m.value}>
                {m.label}
              </option>
            ))}
          </Select>
        </Field>
        <div className="space-y-1">
          <StatusChip tone={tone} label={label} busy={checking} />
          {status && (
            <p className="text-[13px] text-muted" aria-label="Prompt helper status">
              {status.message}
            </p>
          )}
        </div>
      </div>
    </Card>
  )
}

export function SettingsPage() {
  const version = useApp((s) => s.version)
  return (
    <div className="mx-auto max-w-3xl space-y-6 p-8">
      <PageTitle title="Settings" />
      <ServersCard />
      <ModelsCheckSection />
      <LibraryCard />
      <MemoryCard />
      <PromptHelperCard />
      <PhoneAccessSection />
      <NotificationsSection />
      <DefaultsCard />
      <p className="text-xs text-faint tabular-nums">RulZ Render {version}</p>
    </div>
  )
}
