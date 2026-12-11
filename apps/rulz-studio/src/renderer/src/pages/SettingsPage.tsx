import { ExternalLink, FolderOpen, Plus, RefreshCw, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Button, Card, Field, Input, NumberInput, PageTitle, Segmented, StatusChip, Switch } from '../components/ui'
import { api } from '../lib/api'
import { gpuOptions, serverLabel } from '../lib/create'
import { guard, notifyInfo } from '../lib/notify'
import { useApp } from '../stores/app'
import { useServers } from '../stores/servers'

function ServersCard() {
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const add = useServers((s) => s.addManual)
  const remove = useServers((s) => s.removeManual)
  const setEnabled = useServers((s) => s.setEnabled)
  const refresh = useServers((s) => s.refresh)
  const [name, setName] = useState('')
  const [url, setUrl] = useState('')
  const [adding, setAdding] = useState(false)
  const canAdd = name.trim() !== '' && /^https?:\/\/\S+$/i.test(url.trim())

  return (
    <Card
      title="Servers"
      description="Studio never starts or stops a server. Use RulZ ComfyUI Launcher for that."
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
                  <span className="text-xs text-faint">{s.source === 'launcher' ? 'From ComfyUI Launcher' : 'Added by hand'}</span>
                </div>
                <div className="text-xs text-faint">{s.url}</div>
              </div>
              <StatusChip tone={st?.online ? 'ok' : 'danger'} label={st?.online ? 'Online' : 'Offline'} />
              <Switch label={`Use ${s.name}`} checked={s.enabled} onCheckedChange={(v) => void setEnabled(s.id, v)} />
              <Button size="sm" onClick={() => void guard(() => api().servers.openPage(s.id))}>
                <ExternalLink size={14} />
                Open page
              </Button>
              {s.source === 'manual' && (
                <Button size="sm" variant="danger" onClick={() => void remove(s.id)}>
                  <Trash2 size={14} />
                  Remove
                </Button>
              )}
            </li>
          )
        })}
        {servers.length === 0 && <li className="text-[13px] text-muted">No servers yet. Start one in RulZ ComfyUI Launcher or add one below.</li>}
      </ul>
      {adding ? (
        <div className="mt-4 flex flex-wrap items-end gap-3">
          <Field label="Name">
            <Input aria-label="Server name" placeholder="Studio PC (:8188)" value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label="Address">
            <Input aria-label="Server address" placeholder="http://127.0.0.1:8188" value={url} onChange={(e) => setUrl(e.target.value)} />
          </Field>
          <Button
            disabled={!canAdd}
            onClick={async () => {
              if (await add(name.trim(), url.trim().replace(/\/+$/, ''))) {
                setName('')
                setUrl('')
                setAdding(false)
              }
            }}
          >
            Add server
          </Button>
          <Button variant="ghost" onClick={() => setAdding(false)}>
            Cancel
          </Button>
        </div>
      ) : (
        <Button className="mt-4" size="sm" onClick={() => setAdding(true)}>
          <Plus size={14} />
          Add server
        </Button>
      )}
    </Card>
  )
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
      {result && <p className="mt-3 text-[13px] text-muted">{result}</p>}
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
        hint="Studio only sends a job that makes a server load a model when this much WSL memory stays free after the load."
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
  const options = gpuOptions(servers, statuses)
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

export function SettingsPage() {
  const version = useApp((s) => s.version)
  return (
    <div className="mx-auto max-w-3xl space-y-6 p-8">
      <PageTitle title="Settings" />
      <ServersCard />
      <LibraryCard />
      <MemoryCard />
      <DefaultsCard />
      <p className="text-xs text-faint tabular-nums">RulZ Studio {version}</p>
    </div>
  )
}
