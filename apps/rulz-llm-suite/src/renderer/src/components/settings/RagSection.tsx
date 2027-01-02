import { FolderPlus, RefreshCw, Search, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'
import { toast } from 'sonner'
import { isLlamaModel } from '@shared/basalt'
import { RAG_BUDGET_MAX, RAG_BUDGET_MIN, RAG_TOPK_MAX, sourceLabel, type RagHit, type RagSettings } from '@shared/rag'
import { errorMessage, invoke } from '../../lib/api'
import { relativeTime } from '../../lib/format'
import { useApp } from '../../stores/app'
import { useModels } from '../../stores/models'
import { useRag } from '../../stores/rag'
import { Button, Field, IconButton, Input, NumberInput, ProgressBar, Select, Switch } from '../ui'

const EMBED_NAME = /embed|bge|e5|gte|minilm|arctic|jina|nomic|mxbai|retriev/i

/** Settings and folders for document folders (0.80.0). */
export function RagSection() {
  const settings = useApp((s) => s.settings)
  const update = useApp((s) => s.updateSettings)
  const models = useModels((s) => s.models)
  const folders = useRag((s) => s.folders)
  const [error, setError] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [hits, setHits] = useState<RagHit[] | null>(null)
  const [searching, setSearching] = useState(false)
  const local = useMemo(() => models.filter((m) => isLlamaModel(m) && !m.error), [models])
  const likely = local.filter((m) => EMBED_NAME.test(m.name) || EMBED_NAME.test(m.info?.architecture ?? ''))
  const others = local.filter((m) => !likely.includes(m))
  if (!settings) return null
  const rag = settings.rag
  const set = (patch: Partial<RagSettings>): void => void update({ rag: { ...rag, ...patch } })
  const add = async (): Promise<void> => {
    setError(null)
    const dir = await invoke('dialog:pickFolder', { title: 'Choose a folder of documents to index' })
    if (!dir) return
    try {
      const r = await invoke('rag:add', dir)
      if (!r.ok) setError(r.error)
    } catch (e) {
      setError(errorMessage(e))
    }
  }
  const search = async (): Promise<void> => {
    setSearching(true)
    setHits(null)
    setError(null)
    try {
      const r = await invoke('rag:search', folders.map((f) => f.id), query)
      if (r.ok) setHits(r.hits)
      else setError(r.error)
    } catch (e) {
      setError(errorMessage(e))
    } finally {
      setSearching(false)
    }
  }
  return (
    <>
      <Field
        label="Embedding model"
        hint="A small GGUF embedding model from your models folder (for example nomic-embed-text, bge-small or multilingual-e5). Changing it re-indexes the folders when they next update."
      >
        <Select value={rag.embeddingModelId ?? ''} onChange={(e) => set({ embeddingModelId: e.target.value || null })}>
          <option value="">None chosen</option>
          {likely.length > 0 && (
            <optgroup label="Embedding models">
              {likely.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </optgroup>
          )}
          <optgroup label="Other models">
            {others.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </optgroup>
        </Select>
      </Field>
      <div className="grid grid-cols-3 gap-3">
        <Field label="GPU layers" hint="0 = CPU only, leaving the GPUs to the chat model">
          <NumberInput value={rag.gpuLayers} min={0} max={999} onChange={(v) => set({ gpuLayers: v ?? 0 })} />
        </Field>
        <Field label="Parts per message" hint={`1 to ${RAG_TOPK_MAX}`}>
          <NumberInput value={rag.topK} min={1} max={RAG_TOPK_MAX} onChange={(v) => v && set({ topK: v })} />
        </Field>
        <Field label="Most tokens they take" hint={`${RAG_BUDGET_MIN} to ${RAG_BUDGET_MAX}`}>
          <NumberInput value={rag.budgetTokens} min={RAG_BUDGET_MIN} max={RAG_BUDGET_MAX} step={100} onChange={(v) => v && set({ budgetTokens: v })} />
        </Field>
      </div>
      <Field inline label="Also for OpenRouter chats" hint="Off: chats with OpenRouter models get no document parts, so your files' text stays on this PC.">
        <Switch checked={rag.allowCloud} onCheckedChange={(v) => set({ allowCloud: v })} />
      </Field>

      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <div className="text-[13px] font-medium">Folders</div>
          <Button size="sm" onClick={() => void add()}>
            <FolderPlus size={14} /> Add folder
          </Button>
        </div>
        {!folders.length && <div className="text-xs text-muted">No folders yet. Notes, Markdown, text, code, PDFs and Word, Excel and PowerPoint files are read (scanned PDFs and pictures have no text). Your files are only read, never changed.</div>}
        {folders.map((f) => (
          <div key={f.id} className="rounded-md border border-border px-3 py-2">
            <div className="flex items-center gap-2">
              <div className="min-w-0 flex-1">
                <div className="truncate text-[13px]">{f.name}</div>
                <div className="truncate text-[11px] text-faint">{f.path}</div>
              </div>
              <div className="shrink-0 text-right text-[11px] text-muted">
                {f.state === 'indexing'
                  ? f.progress?.total
                    ? `Indexing ${f.progress.done} of ${f.progress.total} files`
                    : 'Indexing…'
                  : `${f.files} files · ${f.chunks} parts${f.skipped ? ` · ${f.skipped} skipped` : ''}${f.cut ? ` · ${f.cut} only partly indexed (very long)` : ''}${f.indexedAt ? ` · ${relativeTime(f.indexedAt)}` : ''}`}
              </div>
              <IconButton label="Index again (changed files)" disabled={f.state === 'indexing'} onClick={() => void invoke('rag:reindex', f.id, false).catch((e) => toast.error(errorMessage(e)))}>
                <RefreshCw size={14} />
              </IconButton>
              <IconButton label="Remove (deletes only the index)" onClick={() => void invoke('rag:remove', f.id).catch((e) => toast.error(errorMessage(e)))}>
                <Trash2 size={14} />
              </IconButton>
            </div>
            {f.state === 'indexing' && f.progress?.total ? <ProgressBar className="mt-1.5" value={f.progress.done / f.progress.total} /> : null}
            {f.error && <div className="mt-1 text-[11px] text-danger">{f.error}</div>}
          </div>
        ))}
      </div>

      {folders.length > 0 && (
        <Field label="Try a search" hint="Shows which parts a message like this would get, from all folders.">
          <div className="flex gap-1.5">
            <Input value={query} placeholder="What does my note say about…" onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && query.trim() && void search()} />
            <Button disabled={!query.trim() || searching} onClick={() => void search()}>
              <Search size={14} /> {searching ? 'Searching…' : 'Search'}
            </Button>
          </div>
        </Field>
      )}
      {error && <div className="text-xs text-danger">{error}</div>}
      {hits && (
        <div className="space-y-2">
          {!hits.length && <div className="text-xs text-muted">Nothing found (are the folders indexed with this model?).</div>}
          {hits.map((h, i) => (
            <div key={i} className="rounded-md border border-border px-3 py-2 text-xs">
              <div className="mb-1 flex justify-between gap-2 text-muted">
                <span className="truncate">
                  {h.folder}/{sourceLabel(h)}
                </span>
                <span className="font-mono">{h.score.toFixed(3)}</span>
              </div>
              <div className="line-clamp-4 whitespace-pre-wrap text-text">{h.text}</div>
            </div>
          ))}
        </div>
      )}
    </>
  )
}
