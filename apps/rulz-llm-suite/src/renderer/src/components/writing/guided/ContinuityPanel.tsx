import { useState } from 'react'
import { LoaderCircle } from 'lucide-react'
import { templateOfKind } from '@shared/guidedTemplates'
import type { GuidedContinuityItem, GuidedItemEdit } from '@shared/guidedScene'
import { continuityModel, earlierRows, shortTime, supersededModel, type ContinuityModel, type ContinuitySection, type EarlierRow, type ItemRow } from '../../../lib/guidedSceneView'
import { useGuided } from '../../../stores/guided'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { useNovel } from '../../../stores/novel'
import { Badge, Button, Textarea } from '../../ui'
import { Section, TypedNotice } from './SceneParts'

const rec = (v: unknown): Record<string, unknown> => (typeof v === 'object' && v !== null ? (v as Record<string, unknown>) : {})

/** The text an item's Edit starts from. */
function initialValue(item: GuidedContinuityItem, kind: 'text' | 'fact'): GuidedItemEdit {
  const a = rec(item.after)
  return kind === 'text' ? { kind: 'text', text: typeof a.summary === 'string' ? a.summary : '' } : { kind: 'fact', value: typeof a.value === 'string' ? a.value : '' }
}

function ItemEditor({ item, kind }: { item: GuidedContinuityItem; kind: 'text' | 'fact' }) {
  useGuidedScene((s) => s.tick)
  const approvalId = useGuidedScene((s) => s.view?.continuity?.approvalId ?? '')
  const calling = useGuidedScene((s) => s.calling)
  const store = useGuidedScene.getState()
  const id = `${approvalId}/${item.id}`
  const raw = store.typed('itemEdit', id)
  let value = ''
  try {
    const v = (JSON.parse(raw) as { value?: GuidedItemEdit }).value
    value = v?.kind === 'text' ? v.text : (v?.value ?? '')
  } catch {
    value = ''
  }
  const rev = (() => {
    try {
      return (JSON.parse(raw) as { rev: number }).rev
    } catch {
      return item.rev
    }
  })()
  const write = (text: string): void => store.setTyped('itemEdit', id, JSON.stringify({ rev, value: kind === 'text' ? { kind: 'text', text } : { kind: 'fact', value: text } }))
  return (
    <div className="space-y-1.5">
      <Textarea aria-label={`Edit: ${item.label}`} rows={3} value={value} onChange={(e) => write(e.target.value)} />
      <TypedNotice kind="itemEdit" id={id} />
      <div className="flex gap-2">
        <Button size="sm" variant="primary" disabled={calling > 0 || value.trim() === ''} onClick={() => void store.saveItemEdit(item)}>
          Save
        </Button>
        <Button size="sm" variant="ghost" onClick={() => store.useTheirs('itemEdit', id)}>
          Cancel
        </Button>
      </div>
    </div>
  )
}

function ItemLine({ row }: { row: ItemRow }) {
  useGuidedScene((s) => s.tick)
  const calling = useGuidedScene((s) => s.calling)
  const approvalId = useGuidedScene((s) => s.view?.continuity?.approvalId ?? '')
  const store = useGuidedScene.getState()
  const { item } = row
  const editing = store.typedState('itemEdit', `${approvalId}/${item.id}`).dirty
  const off = calling > 0
  const openEntryWizard = (): void => {
    const entryId = item.target.kind === 'entry' ? item.target.entryId : null
    const entry = entryId ? useNovel.getState().state?.bible.find((e) => e.id === entryId) : null
    const template = entry ? templateOfKind(entry.kind) : null
    if (entryId && template) useGuided.getState().openWizard(template, entryId)
    else void useGuided.getState().openInEditor(null)
  }
  return (
    <li className="space-y-1.5 rounded-lg border border-border p-2.5">
      <div className="flex flex-wrap items-center gap-2">
        <span className="min-w-0 flex-1 text-[13px] break-words">{item.label}</span>
        <Badge tone={row.tone}>{row.statusLabel}</Badge>
        {row.settling && <LoaderCircle size={14} className="animate-spin text-muted" aria-label="Settling" />}
      </div>
      {row.reason && <p className="text-xs text-warn-text">{row.reason}</p>}
      {row.replacesLine && <p className="text-xs break-words text-muted">{row.replacesLine}</p>}
      {editing && (row.editKind === 'text' || row.editKind === 'fact') ? (
        <ItemEditor item={item} kind={row.editKind} />
      ) : (
        <div className="flex flex-wrap gap-2">
          {row.canUndo && (
            <Button size="sm" disabled={off} onClick={() => void store.undoItem(item)}>
              {row.undoLabel}
            </Button>
          )}
          {row.canEdit && (
            <Button
              size="sm"
              disabled={off}
              onClick={() => {
                if (row.editKind === 'entry') openEntryWizard()
                else if (row.editKind) store.beginItemEdit(item, initialValue(item, row.editKind))
              }}
            >
              Edit
            </Button>
          )}
          {row.add && (
            <Button size="sm" onClick={() => useGuided.getState().openNew(row.add!.template, { name: row.add!.name, line: row.add!.description })}>
              Add to the story bible
            </Button>
          )}
        </div>
      )}
    </li>
  )
}

/** A step that failed: its error, and the reply (the whole kept reply when main has it, else the cut one of the record). */
function FailureLine({ failure: f }: { failure: ContinuityModel['failures'][number] }) {
  const [shown, setShown] = useState<{ text: string; cut: boolean } | null>(null)
  const [busy, setBusy] = useState(false)
  const canShow = f.raw !== '' || f.replyId !== null
  const toggle = async (): Promise<void> => {
    if (shown) return setShown(null)
    if (f.replyId) {
      setBusy(true)
      const r = await useGuidedScene.getState().replyText(f.replyId)
      setBusy(false)
      if (r) return setShown(r)
    }
    if (f.raw) setShown({ text: f.raw, cut: true })
  }
  return (
    <div className="space-y-1 text-xs text-danger-text">
      <p>
        {f.label}: {f.error}
      </p>
      {canShow && (
        <Button size="sm" variant="ghost" disabled={busy} onClick={() => void toggle()}>
          {shown ? 'Hide the reply' : 'Show the full reply'}
        </Button>
      )}
      {shown && (
        <>
          {shown.cut && <p>This is only the first part of the reply.</p>}
          <pre className="max-h-40 overflow-auto rounded-lg bg-panel-2 p-2 font-mono break-words whitespace-pre-wrap text-body">{shown.text}</pre>
          <Button size="sm" variant="ghost" onClick={() => void navigator.clipboard.writeText(shown.text).then(() => undefined, () => undefined)}>
            Copy
          </Button>
        </>
      )}
    </div>
  )
}

function GroupList({ groups }: { groups: ContinuitySection['groups'] }) {
  return (
    <>
      {groups.map((g) => (
        <div key={g.step} className="space-y-1.5">
          <h4 className="text-xs font-semibold text-faint">{g.label}</h4>
          <ul className="space-y-1.5">
            {g.rows.map((r) => (
              <ItemLine key={r.item.id} row={r} />
            ))}
          </ul>
        </div>
      ))}
    </>
  )
}

/** One earlier approval, read only: the record is read when it is unfolded (guided:supersededRecord). */
function EarlierItem({ row }: { row: EarlierRow }) {
  const entry = useGuidedScene((s) => s.superseded[row.approvalId])
  const model = entry && entry !== 'loading' && entry.record ? supersededModel(entry.record) : null
  return (
    <details className="rounded-lg border border-border p-2.5" onToggle={(e) => (e.currentTarget as HTMLDetailsElement).open && void useGuidedScene.getState().loadSuperseded(row.approvalId)}>
      <summary className="cursor-pointer text-[13px]">
        Approved {shortTime(row.at)} <span className="text-xs text-faint">· {row.replacedBy}</span>
      </summary>
      <div className="mt-2 space-y-2">
        {!row.hasRecord && <p className="text-xs text-muted">This approval has no saved record.</p>}
        {row.hasRecord && entry === 'loading' && <p className="text-xs text-muted">Reading the record.</p>}
        {row.hasRecord && entry && entry !== 'loading' && !entry.record && <p className="text-xs text-danger-text">{entry.damaged ?? 'The record could not be read.'}</p>}
        {model && (
          <>
            <ul className="flex flex-wrap gap-1.5 text-xs">
              {model.steps.map((s) => (
                <li key={s.name} className="rounded-full border border-border px-2 py-0.5 text-muted">
                  {s.label}: {s.stateLabel}
                </li>
              ))}
            </ul>
            {model.groups.map((g) => (
              <div key={g.step} className="space-y-1">
                <h4 className="text-xs font-semibold text-faint">{g.label}</h4>
                <ul className="space-y-1">
                  {g.rows.map((i) => (
                    <li key={i.id} className="flex flex-wrap items-center gap-2 text-[13px]">
                      <span className="min-w-0 flex-1 break-words">{i.label}</span>
                      <Badge tone={i.tone}>{i.statusLabel}</Badge>
                      {i.reason && <span className="basis-full text-xs text-warn-text">{i.reason}</span>}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
            {model.notes.map((n, i) => (
              <p key={i} className="text-xs text-muted">
                {n}
              </p>
            ))}
          </>
        )}
      </div>
    </details>
  )
}

/** Earlier approvals (12.9): folded and read only. */
function EarlierApprovals() {
  const view = useGuidedScene((s) => s.view)
  const rows = earlierRows(view)
  if (rows.length === 0) return null
  return (
    <details className="space-y-2">
      <summary className="cursor-pointer text-xs font-semibold text-faint">Earlier approvals ({rows.length})</summary>
      <div className="mt-2 space-y-2">
        {rows.map((r) => (
          <EarlierItem key={r.approvalId} row={r} />
        ))}
      </div>
    </details>
  )
}

/**
 * After approval: what continuity saved (summary, new entries, facts, chapter summary), with Undo and Edit per item. After an
 * approval that ran again: this run, what was kept from the earlier approval, what was replaced (folded) and the earlier approvals.
 * While a scene is reopened it shows the record of the approval it was reopened from: Undo and Edit only.
 */
export function ContinuityPanel() {
  const view = useGuidedScene((s) => s.view)
  const refused = useGuidedScene((s) => s.refusedUndo)
  const calling = useGuidedScene((s) => s.calling)
  const conflict = useGuidedScene((s) => s.conflict)
  const can = useSceneCan()
  const store = useGuidedScene.getState()
  if (!view?.index?.approved && !view?.index?.reopened) return null
  const model = continuityModel(view, can, new Set(Object.keys(refused)))
  if (!model.status) return null
  const off = calling > 0
  return (
    <Section title={model.reopened ? 'Continuity of the earlier approval' : 'Continuity'} hint={model.reopened ? 'Undo and Edit still work. Approve to run continuity again for the new text.' : model.statusLabel}>
      {model.explanation && <p className="text-[13px] text-body">{model.explanation}</p>}
      {conflict?.action === 'item' && (
        <p role="alert" className="text-[13px] text-warn-text">
          {conflict.message} Edit it instead.
        </p>
      )}
      {model.steps.length > 0 && (
        <ul className="flex flex-wrap gap-1.5 text-xs">
          {model.steps.map((s) => (
            <li key={s.name} className="rounded-full border border-border px-2 py-0.5 text-muted">
              {s.label}: {s.stateLabel}
            </li>
          ))}
        </ul>
      )}
      {model.sections.map((s) =>
        s.folded ? (
          <details key={s.id} className="space-y-1.5">
            <summary className="cursor-pointer text-xs font-semibold text-faint">
              {s.title} ({s.groups.reduce((n, g) => n + g.rows.length, 0)})
            </summary>
            <div className="mt-1.5 space-y-1.5">
              <GroupList groups={s.groups} />
            </div>
          </details>
        ) : (
          <div key={s.id} className="space-y-1.5">
            {s.title && <h3 className="text-[13px] font-semibold">{s.title}</h3>}
            <GroupList groups={s.groups} />
          </div>
        )
      )}
      {model.notes.map((n, i) => (
        <p key={i} className="text-xs text-muted">
          {n}
        </p>
      ))}
      {model.failures.map((f, i) => (
        <FailureLine key={i} failure={f} />
      ))}
      {(model.retry || model.canStop) && (
        <div className="flex flex-wrap gap-2">
          {model.retry && (
            <Button size="sm" variant="primary" disabled={off} onClick={() => void store.retryContinuity()}>
              {model.retry.label}
            </Button>
          )}
          {model.canStop && (
            <Button size="sm" disabled={off} onClick={() => void store.stopContinuity()}>
              Stop continuity
            </Button>
          )}
        </div>
      )}
      <EarlierApprovals />
    </Section>
  )
}
