import { AlertTriangle, Dices, Loader2, Plus, Search, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { Family, GpuChoice, LoraInfo, RecipeCheck } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import {
  MAX_BATCH,
  STRENGTH_MAX,
  STRENGTH_MIN,
  STRENGTH_STEP,
  canGenerate,
  effectiveGpu,
  enabledTriggers,
  familyLabel,
  filterLoras,
  gpuOptions,
  loraNote,
  missingLines,
  serverLabel,
  serverSummary,
  type LoraEntry
} from '../lib/create'
import { splitFile } from '../lib/format'
import { selectOnlineIds, useCatalog } from '../stores/catalog'
import { useCreate } from '../stores/create'
import { useVideo } from '../stores/video'
import { Card, Chip, NumberInput, Segmented } from './controls'
import { Badge, Button, Field, IconButton, Input, Sheet, Spinner } from './ui'

// Pieces the Create and Video tabs share.

/** The LoRA stack: the entries, a sheet to add one, strength and trigger words for each. */
export function LoraStack({
  entries,
  offered,
  family,
  emptyText,
  onAdd,
  onRemove,
  onStrength,
  onToggle
}: {
  entries: LoraEntry[]
  /** The LoRAs the sheet lists (before the ones already in the stack are taken out). */
  offered: LoraInfo[]
  family: Family
  emptyText: string
  onAdd: (info: LoraInfo) => void
  onRemove: (file: string) => void
  onStrength: (file: string, strength: number) => void
  onToggle: (file: string, word: string) => void
}) {
  const catalog = useCatalog((s) => s.loras)
  const [adding, setAdding] = useState(false)
  const [search, setSearch] = useState('')
  const list = useMemo(() => filterLoras(offered, search, entries.map((l) => l.file)), [offered, search, entries])
  const infoByFile = useMemo(() => new Map(catalog.map((l) => [l.file, l])), [catalog])
  return (
    <Card
      title="LoRAs"
      actions={
        <Button size="sm" onClick={() => setAdding(true)}>
          <Plus size={14} />
          Add LoRA
        </Button>
      }
    >
      {entries.length === 0 ? (
        <p className="text-[13px] text-muted">{emptyText}</p>
      ) : (
        <ul className="space-y-2">
          {entries.map((e) => {
            const { dir, name } = splitFile(e.file)
            const note = loraNote(infoByFile.get(e.file), family)
            const on = new Set(enabledTriggers(e).map((w) => w.toLowerCase()))
            return (
              <li key={e.file} className="space-y-2 rounded-xl border border-border bg-panel-2 p-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0 text-[13px] font-medium break-words">
                    <span className="text-faint">{dir}</span>
                    {name}
                    {note?.kind === 'mismatch' && (
                      <Badge tone="warn" className="ml-2 align-middle">
                        <AlertTriangle size={12} />
                        Trained for {familyLabel(note.family)}
                      </Badge>
                    )}
                    {note?.kind === 'unknown' && (
                      <Badge tone="neutral" className="ml-2 align-middle">
                        Model not known
                      </Badge>
                    )}
                  </div>
                  <IconButton label={`Remove ${name}`} className="-mt-2 -mr-2 size-10" onClick={() => onRemove(e.file)}>
                    <X size={17} />
                  </IconButton>
                </div>
                <div className="flex items-center gap-3">
                  <input
                    type="range"
                    aria-label={`Strength of ${name}`}
                    className="min-w-0 flex-1 accent-[var(--accent)]"
                    min={STRENGTH_MIN}
                    max={STRENGTH_MAX}
                    step={STRENGTH_STEP}
                    value={e.strength}
                    onChange={(ev) => onStrength(e.file, Number(ev.target.value))}
                  />
                  <NumberInput ariaLabel={`Strength number of ${name}`} className="w-20" value={e.strength} min={STRENGTH_MIN} max={STRENGTH_MAX} step={STRENGTH_STEP} onCommit={(v) => onStrength(e.file, v)} />
                </div>
                {e.candidates.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[12px] text-muted">Tap a trigger word to turn it off or on.</p>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {e.candidates.map((w) => (
                        <Chip key={w} toggle active={on.has(w.toLowerCase())} onClick={() => onToggle(e.file, w)}>
                          {w}
                        </Chip>
                      ))}
                    </div>
                  </div>
                )}
              </li>
            )
          })}
        </ul>
      )}
      <Sheet
        open={adding}
        onOpenChange={(o) => {
          setAdding(o)
          if (!o) setSearch('')
        }}
        title="Add a LoRA"
        full
      >
        <div className="space-y-2 px-4 pb-4">
          <div className="relative">
            <Search size={15} className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-faint" />
            <Input aria-label="Search LoRAs" placeholder="Search LoRAs" className="pl-9" value={search} onChange={(e) => setSearch(e.target.value)} />
          </div>
          <ul>
            {list.slice(0, 120).map((l) => (
              <li key={l.file}>
                <button
                  className="flex w-full items-center justify-between gap-2 rounded-lg px-2 py-3 text-left text-[14px] active:bg-hover"
                  onClick={() => {
                    onAdd(l)
                    setAdding(false)
                    setSearch('')
                  }}
                >
                  <span className="min-w-0 break-words">{l.file}</span>
                  {l.family && l.family !== family && <Badge tone="warn">{familyLabel(l.family)}</Badge>}
                </button>
              </li>
            ))}
            {list.length === 0 && <li className="px-2 py-3 text-[13px] text-faint">No LoRA matches.</li>}
            {list.length > 120 && <li className="px-2 py-3 text-[13px] text-faint">Showing the first 120. Type to narrow the list.</li>}
          </ul>
        </div>
      </Sheet>
    </Card>
  )
}

/** The seed field with its roll button; a typed seed is committed when you leave the field. */
export function SeedField({ seed, onType, onRoll }: { seed: number; onType: (seed: number) => void; onRoll: () => void }) {
  const [draft, setDraft] = useState(String(seed))
  const [shown, setShown] = useState(seed)
  const [error, setError] = useState(false)
  if (shown !== seed) {
    setShown(seed)
    setDraft(String(seed))
    setError(false)
  }
  const commit = (): void => {
    const t = draft.trim()
    const n = /^\d+$/.test(t) ? Number(t) : NaN
    if (!Number.isSafeInteger(n) || n > MAX_SEED) return setError(true)
    setError(false)
    if (n !== seed) onType(n)
  }
  return (
    <div className="flex items-start gap-2">
      <div className="min-w-0 flex-1">
        <Input aria-label="Seed" inputMode="numeric" className="font-mono tabular-nums" value={draft} onChange={(e) => setDraft(e.target.value)} onBlur={commit} onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()} />
        {error && <p className="mt-1 text-xs text-danger-text">A whole number from 0 to {MAX_SEED}</p>}
      </div>
      <IconButton label="Roll a new random seed" className="border border-border bg-panel-2" onClick={onRoll}>
        <Dices size={18} />
      </IconButton>
    </div>
  )
}

/** The card choice: Both, or one of the cards that are up. */
export function CardChoice({ gpu, onChange, hint }: { gpu: GpuChoice; onChange: (g: GpuChoice) => void; hint?: string }) {
  const servers = useCatalog((s) => s.servers)
  const statuses = useCatalog((s) => s.statuses)
  const online = selectOnlineIds({ servers, statuses })
  const sum = serverSummary(servers, statuses)
  return (
    <Field label="Card" hint={online.length < sum.total ? `${sum.text}.${hint ? ` ${hint}` : ' Both quietly uses the one that is up.'}` : hint}>
      <Segmented label="Card" value={effectiveGpu(gpu, online)} options={gpuOptions(servers, statuses)} onChange={onChange} />
    </Field>
  )
}

export function BatchField({ count, onChange }: { count: number; onChange: (n: number) => void }) {
  return (
    <Field label="Pictures in this batch" hint={`1 to ${MAX_BATCH}`}>
      <NumberInput ariaLabel="Pictures in this batch" className="w-24" value={count} min={1} max={MAX_BATCH} step={1} onCommit={onChange} />
    </Field>
  )
}

/** The one red button of the tab, with what stops a server from running the recipe. */
export function StartBar({
  checks,
  gpu,
  blocker,
  submitting,
  busyText,
  onStart,
  icon
}: {
  checks: RecipeCheck[] | null
  gpu: GpuChoice
  blocker?: string | null
  submitting: boolean
  busyText?: string | null
  onStart: () => void
  icon: React.ReactNode
}) {
  const servers = useCatalog((s) => s.servers)
  const statuses = useCatalog((s) => s.statuses)
  const loaded = useCatalog((s) => s.loaded)
  const online = selectOnlineIds({ servers, statuses })
  const allowed = canGenerate(checks, effectiveGpu(gpu, online)) && online.length > 0 && !blocker
  const names = useMemo(() => {
    const byId = new Map(statuses.map((s) => [s.id, s]))
    return Object.fromEntries(servers.map((s) => [s.id, serverLabel(s, byId.get(s.id))]))
  }, [servers, statuses])
  const lines = checks ? missingLines(checks, names) : []
  return (
    <div className="space-y-2 border-t border-border bg-panel px-4 py-3">
      {lines.length > 0 && (
        <div className="max-h-28 space-y-1 overflow-y-auto text-[12px] text-warn-text">
          {lines.map((l) => (
            <p key={l} className="flex items-start gap-1.5">
              <AlertTriangle size={14} className="mt-px shrink-0" />
              {l}
            </p>
          ))}
        </div>
      )}
      {loaded && online.length === 0 && (
        <p className="flex items-center gap-1.5 text-[12px] text-danger-text">
          <AlertTriangle size={14} />
          No server is running on the computer. Start one with RulZ ComfyUI Launcher.
        </p>
      )}
      {blocker && <p className="text-center text-[12px] text-faint">{blocker}</p>}
      {busyText && <p className="text-center text-[12px] text-muted">{busyText}</p>}
      <Button variant="primary" size="lg" className="w-full" disabled={!allowed || submitting} onClick={onStart}>
        {submitting ? <Loader2 size={17} className="animate-spin" /> : icon}
        Start
      </Button>
    </div>
  )
}

/** Shown while the recipes are read; when that failed, says why and offers to try again. */
export function LoadingNote({ text, error }: { text: string; error?: string }) {
  const load = useCatalog((s) => s.load)
  if (error) {
    return (
      <div className="space-y-3 p-4">
        <p className="text-[14px] text-danger-text">Couldn't read the recipes from the computer: {error}</p>
        <Button size="sm" onClick={() => void load().then(() => Promise.all([useCreate.getState().init(), useVideo.getState().init()]))}>
          Try again
        </Button>
      </div>
    )
  }
  return (
    <p className="flex items-center gap-2 p-4 text-[14px] text-muted">
      <Spinner className="text-accent" /> {text}
    </p>
  )
}
