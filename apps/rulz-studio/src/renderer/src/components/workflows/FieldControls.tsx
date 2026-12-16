import type { LibraryItem } from '@shared/types'
import { MAX_SEED } from '@shared/types'
import type { WorkflowField, WorkflowValue } from '@shared/workflows'
import { isInputRefValue } from '@shared/workflows'
import { AlertTriangle, ClipboardPaste, Dices, FolderOpen, Images, Lock } from 'lucide-react'
import { useEffect, useRef, useState, type DragEvent, type ReactNode } from 'react'
import { api } from '../../lib/api'
import { cn } from '../../lib/format'
import { guard, notifyError } from '../../lib/notify'
import { CHOICE_SEARCH_MIN, SEED_LABELS, blobToPng, clipboardPicture, fieldLabel, notOnServer } from '../../lib/workflows'
import { useWorkflows } from '../../stores/workflows'
import { seedCommit } from '../create/SeedBatchGpu'
import { Button, Dialog, EmptyState, Field, IconButton, Input, NumberInput, Segmented, Select, Spinner, Switch, Textarea } from '../ui'
import { Combo } from './Combo'

/** Form, layout and the label of a field, for components that are drawn only while a workflow is open. */
export function useFieldLabel(field: WorkflowField): string {
  return useWorkflows((s) => (s.open ? fieldLabel(field, s.open.layout) : field.label))
}

function Hint({ tone = 'quiet', children }: { tone?: 'quiet' | 'warn'; children: ReactNode }) {
  return tone === 'warn' ? (
    <span className="flex items-center gap-1.5 text-xs text-warn-text">
      <AlertTriangle size={12} className="shrink-0" />
      {children}
    </span>
  ) : (
    <span className="text-xs text-faint">{children}</span>
  )
}

// ---------------------------------------------------------------------------------------------
// Choices
// ---------------------------------------------------------------------------------------------
function ChoiceControl({ field, label }: { field: WorkflowField; label: string }) {
  const options = useWorkflows((s) => s.open?.form.choices[field.id]) ?? []
  const stored = useWorkflows((s) => s.values[field.id])
  const setValue = useWorkflows((s) => s.setValue)
  const value = stored ?? field.value ?? ''
  const missing = notOnServer(value, options)
  const pick = (v: string | number): void => setValue(field.id, v)
  return (
    <>
      {options.length > CHOICE_SEARCH_MIN ? (
        <Combo label={label} value={String(value)} options={options} onChange={pick} />
      ) : (
        <Select
          aria-label={label}
          value={String(value)}
          onChange={(e) => {
            const o = options.find((x) => String(x) === e.target.value)
            pick(o ?? e.target.value)
          }}
        >
          {missing || options.length === 0 ? <option value={String(value)}>{String(value) || 'Nothing chosen'}</option> : null}
          {options.map((o) => (
            <option key={String(o)} value={String(o)}>
              {String(o)}
            </option>
          ))}
        </Select>
      )}
      {missing && <Hint tone="warn">Not on this server</Hint>}
      {!missing && options.length === 0 && <Hint>The server gave no list for this one.</Hint>}
    </>
  )
}

// ---------------------------------------------------------------------------------------------
// Pictures
// ---------------------------------------------------------------------------------------------
function GalleryPicker({ open, onOpenChange, onPick }: { open: boolean; onOpenChange: (o: boolean) => void; onPick: (itemId: string) => void }) {
  const [items, setItems] = useState<LibraryItem[] | null>(null)
  const [text, setText] = useState('')
  const ticket = useRef(0)
  useEffect(() => {
    if (!open) return
    const t = ++ticket.current
    setItems(null)
    const timer = setTimeout(
      () => {
        void guard(() => api().library.query({ kind: 'image', sort: 'newest', limit: 60, ...(text.trim() ? { text: text.trim() } : {}) })).then((page) => {
          if (t === ticket.current) setItems(page?.items ?? [])
        })
      },
      text ? 250 : 0
    )
    return () => clearTimeout(timer)
  }, [open, text])
  return (
    <Dialog open={open} onOpenChange={onOpenChange} title="Pick a picture from the Gallery" size="xl">
      <div className="space-y-4">
        <Input aria-label="Search the Gallery" placeholder="Search in the prompt" value={text} onChange={(e) => setText(e.target.value)} />
        {items === null ? (
          <div className="flex items-center gap-2 text-[13px] text-muted">
            <Spinner /> Loading
          </div>
        ) : items.length === 0 ? (
          <EmptyState icon={<Images size={28} />} title="No pictures here">
            Nothing in the Gallery matches. Clear the search to see the newest pictures.
          </EmptyState>
        ) : (
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(120px,1fr))] gap-3">
            {items.map((item) => (
              <li key={item.id}>
                <button
                  type="button"
                  aria-label={`Use the picture ${String(item.settings.values.prompt ?? item.settings.workflow?.name ?? 'from the Gallery').slice(0, 60)}`}
                  onClick={() => {
                    onOpenChange(false)
                    onPick(item.id)
                  }}
                  className="block aspect-square w-full overflow-hidden rounded-lg border border-border bg-media transition-colors hover:border-border-strong"
                >
                  <img src={api().library.mediaUrl(item.id, true)} alt="" loading="lazy" className="size-full object-contain" />
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </Dialog>
  )
}

function ImageControl({ field, label }: { field: WorkflowField; label: string }) {
  const options = useWorkflows((s) => s.open?.form.choices[field.id]) ?? []
  const stored = useWorkflows((s) => s.values[field.id])
  const gone = useWorkflows((s) => s.missingInputs[field.id] === true)
  const setValue = useWorkflows((s) => s.setValue)
  const value = stored ?? field.value ?? ''
  const isRef = typeof value === 'string' && isInputRefValue(value)
  const [busy, setBusy] = useState(false)
  const [over, setOver] = useState(false)
  const [gallery, setGallery] = useState(false)

  const use = async (make: () => Promise<{ ref: string } | null | undefined>): Promise<void> => {
    if (busy) return
    setBusy(true)
    try {
      const info = await make()
      if (info) setValue(field.id, info.ref)
    } catch (e) {
      notifyError(e)
    } finally {
      setBusy(false)
    }
  }
  const fromBlob = (blob: Blob): Promise<void> => use(async () => api().inputs.add(await blobToPng(blob), 'image'))
  const paste = (): Promise<void> =>
    use(async () => {
      const blob = await clipboardPicture().catch(() => {
        throw new Error('The clipboard could not be read. Copy a picture and try again.')
      })
      if (!blob) throw new Error('There is no picture on the clipboard')
      return api().inputs.add(await blobToPng(blob), 'image')
    })
  const onDrop = (e: DragEvent): void => {
    e.preventDefault()
    setOver(false)
    const file = Array.from(e.dataTransfer.files).find((f) => f.type.startsWith('image/'))
    if (file) void fromBlob(file)
    else notifyError(new Error('That is not a picture'))
  }

  return (
    <div className="space-y-2.5">
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setOver(true)
        }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        className={cn('space-y-2.5 rounded-lg border border-dashed p-2.5 transition-colors', over ? 'border-accent bg-accent-soft' : 'border-border')}
      >
        {isRef ? (
          <div className="flex max-h-48 items-center justify-center overflow-hidden rounded-lg border border-border bg-media">
            <img src={api().inputs.mediaUrl(value as string)} alt={`${label}: the chosen picture`} className="max-h-48 object-contain" />
          </div>
        ) : (
          <div className="text-[13px]">
            <div className="break-all text-text">{String(value) || 'No picture chosen'}</div>
            {String(value) && <div className="text-xs text-faint">From ComfyUI&apos;s input folder</div>}
          </div>
        )}
        {gone && <Hint tone="warn">This picture is not in Studio&apos;s copies any more. Choose it again.</Hint>}
        <div className="flex flex-wrap gap-2">
          <Button size="sm" disabled={busy} onClick={() => void use(() => api().inputs.pickFile())}>
            <FolderOpen size={14} />
            Choose a picture...
          </Button>
          <Button size="sm" disabled={busy} onClick={() => void paste()}>
            <ClipboardPaste size={14} />
            Paste
          </Button>
          <Button size="sm" disabled={busy} onClick={() => setGallery(true)}>
            <Images size={14} />
            From the Gallery...
          </Button>
        </div>
        <p className="text-xs text-faint">Or drop a picture here.</p>
      </div>
      {options.length > 0 && (
        <Field label="Or a file already on the server">
          {options.length > CHOICE_SEARCH_MIN ? (
            <Combo label={`${label}: file on the server`} value={isRef ? '' : String(value)} options={options} onChange={(v) => setValue(field.id, v)} />
          ) : (
            <Select aria-label={`${label}: file on the server`} value={isRef ? '' : String(value)} onChange={(e) => setValue(field.id, e.target.value)}>
              {isRef && <option value="">Choose a file</option>}
              {options.map((o) => (
                <option key={String(o)} value={String(o)}>
                  {String(o)}
                </option>
              ))}
            </Select>
          )}
        </Field>
      )}
      <GalleryPicker open={gallery} onOpenChange={setGallery} onPick={(id) => void use(() => api().inputs.fromItem(id))} />
    </div>
  )
}

// ---------------------------------------------------------------------------------------------
// Numbers and seeds
// ---------------------------------------------------------------------------------------------
export function NumberControl({ field, label }: { field: WorkflowField; label: string }) {
  const stored = useWorkflows((s) => s.values[field.id])
  const setValue = useWorkflows((s) => s.setValue)
  const int = field.kind === 'int'
  const value = typeof stored === 'number' ? stored : typeof field.value === 'number' ? field.value : 0
  // The workflow's own value is shown as it is, even outside the range: it changes only when the user types another.
  return (
    <NumberInput
      ariaLabel={label}
      value={value}
      min={field.min ?? Number.MIN_SAFE_INTEGER}
      max={field.max ?? Number.MAX_SAFE_INTEGER}
      step={field.step ?? (int ? 1 : 0.01)}
      onCommit={(v) => setValue(field.id, int ? Math.round(v) : v)}
    />
  )
}

function SeedControl({ field, label }: { field: WorkflowField; label: string }) {
  const state = useWorkflows((s) => s.seeds[field.id])
  const setSeed = useWorkflows((s) => s.setSeed)
  const setMode = useWorkflows((s) => s.setSeedMode)
  const roll = useWorkflows((s) => s.rollSeed)
  const [draft, setDraft] = useState(String(state?.seed ?? 0))
  const [error, setError] = useState(false)
  useEffect(() => {
    setDraft(String(state?.seed ?? 0))
    setError(false)
  }, [state?.seed])
  if (!state) return null
  const commit = (): void => {
    const r = seedCommit(draft, state.seed, useWorkflows.getState().seeds[field.id]?.mode ?? state.mode)
    if (r.error) setError(true)
    else {
      setError(false)
      // A seed typed in Random mode would be thrown away at once: it switches to Fixed.
      if (r.toFixed) setMode(field.id, 'fixed')
      setSeed(field.id, r.seed)
    }
  }
  return (
    <div className="space-y-3">
      <div className="flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <Input
            aria-label={label}
            inputMode="numeric"
            className="font-mono tabular-nums"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onBlur={commit}
            onKeyDown={(e) => {
              if (e.key === 'Enter') commit()
            }}
          />
          {error && <p className="mt-1 text-xs text-danger-text">A whole number from 0 to {MAX_SEED}</p>}
        </div>
        <IconButton label={`Roll a new random seed for ${label}`} className="border border-border bg-panel-2" onClick={() => roll(field.id)}>
          <Dices size={16} />
        </IconButton>
      </div>
      <Segmented
        label={`${label}: how it changes`}
        value={state.mode}
        options={(['random', 'fixed', 'increment'] as const).map((m) => ({ value: m, label: SEED_LABELS[m] }))}
        onChange={(m) => setMode(field.id, m)}
      />
    </div>
  )
}

// ---------------------------------------------------------------------------------------------
// One field, by its kind
// ---------------------------------------------------------------------------------------------
/** A field of the form with its label. `caption` names the node when two fields share a name. */
export function FieldRow({ field, caption }: { field: WorkflowField; caption?: string }) {
  const label = useFieldLabel(field)
  const stored = useWorkflows((s) => s.values[field.id])
  const setValue = useWorkflows((s) => s.setValue)
  const value: WorkflowValue | '' = stored ?? field.value ?? ''
  const title = caption ? (
    <span>
      {label} <span className="font-normal text-faint">{caption}</span>
    </span>
  ) : (
    label
  )

  if (field.seedMode !== undefined) {
    return (
      <Field label={title}>
        <SeedControl field={field} label={label} />
      </Field>
    )
  }
  switch (field.kind) {
    case 'boolean':
      return (
        <div className="flex items-center justify-between gap-3">
          <span className="text-[13px] font-medium">{title}</span>
          <Switch label={label} checked={value === true} onCheckedChange={(v) => setValue(field.id, v)} />
        </div>
      )
    case 'int':
    case 'float':
      return (
        <Field label={title}>
          <NumberControl field={field} label={label} />
        </Field>
      )
    case 'text':
      return (
        <Field label={title}>
          <Input aria-label={label} value={String(value)} onChange={(e) => setValue(field.id, e.target.value)} />
        </Field>
      )
    case 'multiline':
      return (
        <Field label={title}>
          <Textarea
            aria-label={label}
            rows={field.role === 'negative' ? 2 : field.role === 'prompt' ? 5 : 3}
            placeholder={field.role === 'negative' ? 'What to leave out' : undefined}
            value={String(value)}
            onChange={(e) => setValue(field.id, e.target.value)}
          />
        </Field>
      )
    case 'choice':
      return (
        <Field label={title}>
          <ChoiceControl field={field} label={label} />
        </Field>
      )
    case 'image':
      return (
        <Field label={title}>
          <ImageControl field={field} label={label} />
        </Field>
      )
    case 'readonly':
      return (
        <Field label={title} hint="Studio cannot change this one">
          <div className="flex items-start gap-2 rounded-lg border border-border bg-panel-2 px-3 py-2 text-[13px] break-words text-muted">
            <Lock size={14} className="mt-0.5 shrink-0" />
            <span>{String(value) || 'Empty'}</span>
          </div>
        </Field>
      )
  }
}
