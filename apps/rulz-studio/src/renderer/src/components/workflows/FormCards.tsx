import type { WorkflowField } from '@shared/workflows'
import { WORKFLOW_COUNT_MAX } from '@shared/workflows'
import { AlertTriangle, ArrowDown, ArrowLeft, ArrowUp, ChevronDown, Eye, EyeOff, Info, Loader2, RotateCcw, SlidersHorizontal } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { cn } from '../../lib/format'
import {
  buildView,
  sizeGroups,
  duplicateLabels,
  fieldLabel,
  isEmptyLayout,
  outputsLine,
  partOf,
  prettyName,
  workflowGpuOptions,
  effectiveWorkflowGpu,
  okServerIds,
  type LoraRow
} from '../../lib/workflows'
import { selectOnlineIds, useServers } from '../../stores/servers'
import { useWorkflows } from '../../stores/workflows'
import { WorkflowRentalNote } from '../rental/CardLine'
import { Button, Card, ConfirmDialog, Field, Input, NumberInput, Segmented } from '../ui'
import { workflowFocus } from './WorkflowList'
import { FieldRow, NumberControl, useFieldLabel } from './FieldControls'

// ---------------------------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------------------------
export function FormHeader() {
  const open = useWorkflows((s) => s.open)
  const arranging = useWorkflows((s) => s.arranging)
  const submitting = useWorkflows((s) => s.submitting)
  const back = useWorkflows((s) => s.back)
  const setArranging = useWorkflows((s) => s.setArranging)
  const resetLayout = useWorkflows((s) => s.resetLayout)
  const [confirm, setConfirm] = useState(false)
  const backButton = useRef<HTMLButtonElement>(null)
  // opened from the list: its row is gone, so the focus moves on to Back
  useEffect(() => {
    if (!workflowFocus.intoForm) return
    workflowFocus.intoForm = false
    backButton.current?.focus()
  }, [])
  if (!open) return null
  return (
    <div className="flex flex-wrap items-center gap-3 border-b border-border px-4 py-3">
      <Button
        ref={backButton}
        size="sm"
        variant="ghost"
        onClick={() => {
          workflowFocus.row = open.form.path
          back()
        }}
      >
        <ArrowLeft size={14} />
        Back
      </Button>
      <h1 className="min-w-0 flex-1 truncate font-[family-name:var(--font-display)] text-[15px] font-semibold" title={open.form.name}>
        {open.form.name}
      </h1>
      {arranging && (
        <Button size="sm" disabled={isEmptyLayout(open.layout)} onClick={() => setConfirm(true)}>
          <RotateCcw size={14} />
          Reset the arrangement
        </Button>
      )}
      <Button size="sm" disabled={submitting} aria-pressed={arranging} onClick={() => setArranging(!arranging)}>
        <SlidersHorizontal size={14} />
        {arranging ? 'Done arranging' : 'Arrange the form'}
      </Button>
      <ConfirmDialog
        open={confirm}
        onOpenChange={setConfirm}
        title="Reset the arrangement"
        confirmLabel="Reset the arrangement"
        danger
        onConfirm={resetLayout}
      >
        Every name you gave, every field you hid and every move goes back to how the workflow has it. The values you typed stay.
      </ConfirmDialog>
    </div>
  )
}

/** The bar that says ComfyUI has a newer version of the workflow than the form. */
export function ChangedBar() {
  const changed = useWorkflows((s) => s.open?.changed === true)
  const updating = useWorkflows((s) => s.updating)
  const update = useWorkflows((s) => s.update)
  if (!changed) return null
  return (
    <div className="flex flex-wrap items-center gap-3 border-b border-warn/25 bg-warn/10 px-4 py-2.5 text-[13px] text-warn-text">
      <AlertTriangle size={16} className="shrink-0" />
      <span className="min-w-0 flex-1">This workflow was changed in ComfyUI. The form still runs the version you opened before.</span>
      <Button size="sm" disabled={updating} onClick={() => void update()}>
        {updating && <Loader2 size={14} className="animate-spin" />}
        Update the form
      </Button>
    </div>
  )
}

/** What the last update changed, and a failed save of the arrangement. */
export function FormNotes() {
  const updateNote = useWorkflows((s) => s.updateNote)
  const layoutNote = useWorkflows((s) => s.layoutNote)
  const notes = useWorkflows((s) => s.open?.form.notes)
  return (
    <>
      {layoutNote && (
        <p className="flex items-start gap-1.5 text-xs text-danger-text">
          <AlertTriangle size={14} className="mt-px shrink-0" />
          {layoutNote}
        </p>
      )}
      {updateNote && (
        <p className="flex items-start gap-1.5 text-xs text-muted">
          <Info size={14} className="mt-px shrink-0" />
          {updateNote}
        </p>
      )}
      {notes && notes.length > 0 && (
        <ul aria-label="Notes about this workflow" className="space-y-1.5 rounded-lg border border-border bg-panel-2 p-3 text-xs text-muted">
          {notes.map((n) => (
            <li key={n} className="flex items-start gap-1.5">
              <Info size={14} className="mt-px shrink-0 text-faint" />
              {n}
            </li>
          ))}
        </ul>
      )}
    </>
  )
}

// ---------------------------------------------------------------------------------------------
// Arrangement
// ---------------------------------------------------------------------------------------------
/** One field in the arrangement mode: its name, and the buttons that hide it, move it and send it to the other part. */
function ArrangeRow({ field, siblings }: { field: WorkflowField; siblings: string[] | null }) {
  const layout = useWorkflows((s) => s.open?.layout)
  const rename = useWorkflows((s) => s.rename)
  const hide = useWorkflows((s) => s.hide)
  const place = useWorkflows((s) => s.place)
  const move = useWorkflows((s) => s.move)
  const label = useFieldLabel(field)
  const [draft, setDraft] = useState(label)
  useEffect(() => setDraft(label), [label])
  if (!layout) return null
  const isHidden = layout.hidden.includes(field.id)
  const part = partOf(field, layout)
  const inMore = part === 'more'
  const at = siblings ? siblings.indexOf(field.id) : -1
  const commit = (): void => {
    if (draft.trim() !== label) rename(field.id, draft)
  }
  return (
    <div className={cn('space-y-2 rounded-lg border border-border bg-panel-2 p-3', isHidden && 'opacity-60')}>
      <div className="flex items-center gap-2">
        <Input
          aria-label={`Name of ${prettyName(field.label)}${field.group ? ` in ${field.group}` : ''}`}
          value={draft}
          maxLength={80}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === 'Enter') commit()
            if (e.key === 'Escape') setDraft(label)
          }}
        />
        {isHidden && (
          <span className="inline-flex shrink-0 items-center gap-1 text-xs text-muted">
            <EyeOff size={12} />
            Hidden
          </span>
        )}
      </div>
      <div className="flex flex-wrap gap-1.5">
        {siblings && (
          <>
            <Button size="sm" aria-label={`Move ${label} up`} disabled={at <= 0} onClick={() => move(field.id, siblings, -1)}>
              <ArrowUp size={14} />
              Up
            </Button>
            <Button size="sm" aria-label={`Move ${label} down`} disabled={at < 0 || at >= siblings.length - 1} onClick={() => move(field.id, siblings, 1)}>
              <ArrowDown size={14} />
              Down
            </Button>
          </>
        )}
        <Button size="sm" aria-label={`${isHidden ? 'Show' : 'Hide'} ${label}`} onClick={() => hide(field.id, !isHidden)}>
          {isHidden ? <Eye size={14} /> : <EyeOff size={14} />}
          {isHidden ? 'Show' : 'Hide'}
        </Button>
        <Button size="sm" aria-label={inMore ? `Move ${label} to the main part` : `Move ${label} to More settings`} onClick={() => place(field.id, inMore ? 'main' : 'more')}>
          {inMore ? 'To the main part' : 'To More settings'}
        </Button>
      </div>
      {field.group && <p className="text-xs text-faint">{field.group}</p>}
    </div>
  )
}

/** A list of fields as the page draws them: the controls, or the arrangement rows. */
function FieldList({ fields, groupCaption = true }: { fields: WorkflowField[]; groupCaption?: boolean }) {
  const layout = useWorkflows((s) => s.open?.layout)
  const arranging = useWorkflows((s) => s.arranging)
  const dup = useMemo(() => (layout ? duplicateLabels(fields, layout) : new Set<string>()), [fields, layout])
  const ids = useMemo(() => fields.map((f) => f.id), [fields])
  if (!layout) return null
  return (
    <div className="space-y-4">
      {fields.map((f) =>
        arranging ? (
          <ArrangeRow key={f.id} field={f} siblings={ids} />
        ) : (
          <FieldRow key={f.id} field={f} caption={groupCaption && f.group && dup.has(fieldLabel(f, layout)) ? f.group : undefined} />
        )
      )}
    </div>
  )
}

function LoraRows({ rows }: { rows: LoraRow[] }) {
  const layout = useWorkflows((s) => s.open?.layout)
  const arranging = useWorkflows((s) => s.arranging)
  const leads = useMemo(() => rows.map((r) => r.fields[0].id), [rows])
  if (!layout) return null
  return (
    <div className="space-y-4">
      {rows.map((row) => {
        const lora = row.fields.filter((f) => f.role === 'lora')
        const strengths = row.fields.filter((f) => f.role !== 'lora')
        if (arranging) {
          return (
            <div key={row.group + row.fields[0].id} className="space-y-2">
              {row.fields.map((f, i) => (
                <ArrangeRow key={f.id} field={f} siblings={i === 0 ? leads : null} />
              ))}
            </div>
          )
        }
        return (
          <div key={row.group + row.fields[0].id} className="space-y-3">
            {row.group && row.fields.length > 0 && rows.length > 1 && <p className="text-xs font-medium text-muted">{row.group}</p>}
            <div className="flex items-end gap-3">
              {lora.map((f) => (
                <div key={f.id} className="min-w-0 flex-1">
                  <FieldRow field={f} />
                </div>
              ))}
              {strengths.length === 1 && (
                <div className="w-28 shrink-0">
                  <StrengthField field={strengths[0]} />
                </div>
              )}
            </div>
            {strengths.length > 1 && (
              <div className="grid grid-cols-2 gap-3">
                {strengths.map((f) => (
                  <StrengthField key={f.id} field={f} />
                ))}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

function StrengthField({ field }: { field: WorkflowField }) {
  const label = useFieldLabel(field)
  return (
    <Field label={label}>
      <NumberControl field={field} label={label} />
    </Field>
  )
}

// ---------------------------------------------------------------------------------------------
// The cards
// ---------------------------------------------------------------------------------------------
export function FormCards() {
  const open = useWorkflows((s) => s.open)
  const arranging = useWorkflows((s) => s.arranging)
  const view = useMemo(() => (open ? buildView(open.form.fields, open.layout, arranging) : null), [open, arranging])
  if (!open || !view) return null
  const hasAny =
    view.prompts.length + view.pictures.length + view.sizes.length + view.models.length + view.loras.length + view.extras.length + view.seeds.length + view.more.length > 0
  return (
    <>
      {view.prompts.length > 0 && (
        <Card title="Prompt">
          <FieldList fields={view.prompts} />
        </Card>
      )}
      {view.pictures.length > 0 && (
        <Card title="Pictures">
          <FieldList fields={view.pictures} />
        </Card>
      )}
      {view.sizes.length > 0 && (
        <Card title="Size">
          {arranging ? (
            <FieldList fields={view.sizes} />
          ) : (
            <div className="space-y-4">
              {sizeGroups(view.sizes).map((g) => (
                <div key={g.group || g.fields[0].id} className="space-y-2">
                  {g.titled && <p className="text-xs font-medium text-muted">{g.group}</p>}
                  <div className="grid grid-cols-2 gap-3">
                    {g.fields.map((f) => (
                      <FieldRow key={f.id} field={f} />
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}
      {view.models.length > 0 && (
        <Card title="Models">
          <FieldList fields={view.models} />
        </Card>
      )}
      {view.loras.length > 0 && (
        <Card title="LoRAs">
          <LoraRows rows={view.loras} />
        </Card>
      )}
      {view.extras.length > 0 && (
        <Card title="Settings">
          <FieldList fields={view.extras} />
        </Card>
      )}
      <SeedBatchCard seeds={view.seeds} />
      <MoreSettingsCard groups={view.more} />
      {!hasAny && (
        <p className="text-[13px] text-muted">This workflow has nothing to set here. Press Generate to run it as it is.</p>
      )}
    </>
  )
}

function SeedBatchCard({ seeds }: { seeds: WorkflowField[] }) {
  const count = useWorkflows((s) => s.count)
  const setCount = useWorkflows((s) => s.setCount)
  const gpu = useWorkflows((s) => s.gpu)
  const setGpu = useWorkflows((s) => s.setGpu)
  const form = useWorkflows((s) => s.open?.form)
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  if (!form) return null
  const online = selectOnlineIds({ servers, statuses })
  const ok = okServerIds(form, online)
  const options = workflowGpuOptions(form, servers, statuses)
  return (
    <Card title="Seed, runs and card">
      <div className="space-y-4">
        <FieldList fields={seeds} />
        <Field label="Runs" hint={`1 to ${WORKFLOW_COUNT_MAX}. ${outputsLine(form.outputs)}.`}>
          <NumberInput ariaLabel="Runs" className="w-24" value={count} min={1} max={WORKFLOW_COUNT_MAX} step={1} onCommit={setCount} />
        </Field>
        {options.length > 0 ? (
          <Field label="Card">
            <Segmented label="Card" value={effectiveWorkflowGpu(gpu, ok)} options={options} onChange={setGpu} />
            <WorkflowRentalNote />
          </Field>
        ) : (
          <p className="text-xs text-faint">No running server has every node this workflow needs.</p>
        )}
      </div>
    </Card>
  )
}

function MoreSettingsCard({ groups }: { groups: ReturnType<typeof buildView>['more'] }) {
  const arranging = useWorkflows((s) => s.arranging)
  const [open, setOpen] = useState(false)
  if (groups.length === 0) return null
  const shown = open || arranging
  const total = groups.reduce((n, g) => n + g.fields.length, 0)
  return (
    <Card>
      <button
        type="button"
        aria-expanded={shown}
        disabled={arranging}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between font-[family-name:var(--font-display)] text-[15px] font-semibold disabled:cursor-default"
      >
        <span>
          More settings <span className="text-[13px] font-normal text-faint tabular-nums">({total})</span>
        </span>
        <ChevronDown size={16} className={cn('text-muted transition-transform', shown && 'rotate-180')} />
      </button>
      {shown && (
        <div className="mt-4 space-y-5">
          {groups.map((g) => (
            <section key={g.group || 'workflow'} aria-label={g.group || 'Other settings'} className="space-y-3">
              <h3 className="text-xs font-medium text-muted">{g.group || 'Other settings'}</h3>
              <FieldList fields={g.fields} groupCaption={false} />
            </section>
          ))}
        </div>
      )}
    </Card>
  )
}
