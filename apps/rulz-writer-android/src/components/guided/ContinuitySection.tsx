import { useMemo } from 'react'
import { GUIDED_CONTINUITY_DAMAGED_MESSAGE, GUIDED_CONTINUITY_STOPPED_NOTE, continuityBlockedMessage, continuityCounts, continuityStatusOf, type GuidedContinuityItem, type GuidedEntryValue } from '@shared/guidedScene'
import {
  ITEM_STATUS_LABEL,
  draftKey,
  finishedOf,
  itemCanEdit,
  itemCanUndo,
  itemEditText,
  itemOwnerId,
  itemsByStep,
  nextOf,
  sceneWhere
} from '../../lib/guidedScene'
import { useGuided } from '../../stores/guided'
import { useGuidedScene } from '../../stores/guidedScene'
import { useProject } from '../../stores/project'
import { Badge, Button } from '../ui'
import { Card, ConflictNote, DraftArea, Line, useOpenInEditor, useScene } from './SceneSheet'

/** The approved step: "Saved for continuity" with each item's Undo and Edit, then the next scene. */
export function ContinuitySection() {
  const ctx = useScene()!
  const { view, can, live } = ctx
  const ix = view.index!
  const record = view.continuity
  const status = continuityStatusOf(ix, record)
  const changedSince = !!ix.approved && view.file.hash !== ix.approved.fileHash
  const retry = useGuidedScene((s) => s.retryContinuity)
  const stopContinuity = useGuidedScene((s) => s.stopContinuity)
  const setRaw = useGuidedScene((s) => s.setRaw)
  const showReply = useGuidedScene((s) => s.showReply)
  const openInEditor = useOpenInEditor()
  const counts = record ? continuityCounts(record) : null
  const steps = useMemo(() => (record ? itemsByStep(record) : []), [record])

  return (
    <div className="space-y-4">
      <Card>
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="ok">Approved</Badge>
          {changedSince && <Badge tone="warn">Changed since approval</Badge>}
          {ix.approved && <span className="text-[12.5px] text-faint">{new Date(ix.approved.at).toLocaleString()}</span>}
        </div>
        {changedSince && (
          <>
            <Line tone="warn">The scene file was changed after you approved it. What was saved for continuity is from the approved text.</Line>
            <Button size="sm" onClick={openInEditor}>
              Open in the Editor
            </Button>
          </>
        )}
      </Card>

      <Card>
        <h2 className="text-[15px] font-medium">Saved for continuity</h2>
        {status === 'waiting' && (
          <>
            <Line>{live ? 'Waiting for the model…' : 'Continuity has not run yet. It saves a summary, new characters, places and things, and what changed.'}</Line>
            <Button variant="primary" disabled={!can('retryContinuity')} onClick={() => void retry()}>
              Save continuity now
            </Button>
          </>
        )}
        {status === 'running' && <Line>Saving what this scene changed…</Line>}
        {status === 'saved' && counts && <Line>{counts.total === 0 ? 'Nothing needed saving for this scene.' : `${counts.saved} of ${counts.total} item${counts.total === 1 ? '' : 's'} saved.`}</Line>}
        {(status === 'partial' || status === 'failed') && (
          <>
            <Line tone="warn">{status === 'failed' ? 'Saving for continuity did not work.' : counts ? `${counts.saved} of ${counts.total} items were saved; the rest were not.` : 'Some items were not saved.'}</Line>
            <div className="flex flex-wrap gap-2">
              <Button variant="primary" disabled={!can('retryContinuity')} onClick={() => void retry()}>
                Retry continuity
              </Button>
              <Button disabled={!can('stopContinuity')} onClick={() => void stopContinuity()}>
                Stop continuity for this scene
              </Button>
            </div>
          </>
        )}
        {status === 'blocked' && record && (
          <>
            <Line tone="warn">{continuityBlockedMessage(record)}</Line>
            <Button disabled={!can('stopContinuity')} onClick={() => void stopContinuity()}>
              Stop continuity for this scene
            </Button>
          </>
        )}
        {status === 'damaged' && (
          <>
            <Line tone="warn">{GUIDED_CONTINUITY_DAMAGED_MESSAGE}</Line>
            <Button disabled={!can('stopContinuity')} onClick={() => void stopContinuity()}>
              Stop continuity for this scene
            </Button>
          </>
        )}
        {status === 'ended' && <Line>{GUIDED_CONTINUITY_STOPPED_NOTE}. What was saved stays.</Line>}
      </Card>

      {record &&
        status !== 'damaged' &&
        steps
          .filter((s) => s.items.length > 0 || record.steps[s.step] === 'failed')
          .map((s) => (
            <Card key={s.step}>
              <div className="flex items-center gap-2">
                <h3 className="min-w-0 flex-1 text-[14.5px] font-medium">{s.title}</h3>
                <span className="text-[12.5px] text-faint">{s.state}</span>
              </div>
              {s.items.map(({ item, index }) => (
                <Item key={item.id} item={item} index={index} approvalId={record.approvalId} />
              ))}
              {record.failures
                .filter((f) => f.step === s.step)
                .map((f, i) => (
                  <div key={i} className="space-y-1.5">
                    <Line tone="danger">{f.error}</Line>
                    {(f.raw || record.replies?.[f.step]) && (
                      <Button size="sm" onClick={() => (record.replies?.[f.step] ? void showReply(record.replies[f.step]!, 'The reply') : setRaw({ title: 'The reply', text: f.raw }))}>
                        Show the reply
                      </Button>
                    )}
                  </div>
                ))}
            </Card>
          ))}
      {record && record.notes.length > 0 && (
        <Card>
          {record.notes.map((n) => (
            <Line key={n} tone="faint">
              {n}
            </Line>
          ))}
        </Card>
      )}

      <NextScene />
    </div>
  )
}

function Item({ item, index, approvalId }: { item: GuidedContinuityItem; index: number; approvalId: string }) {
  const ctx = useScene()!
  const { can } = ctx
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const sceneId = useGuidedScene((s) => s.openId) ?? ''
  const editing = useGuidedScene((s) => s.drafts[draftKey(folder, sceneId, 'itemEdit', index)])
  const setDraft = useGuidedScene((s) => s.setDraft)
  const removeDraft = useGuidedScene((s) => s.removeDraft)
  const undo = useGuidedScene((s) => s.undoItem)
  const edit = useGuidedScene((s) => s.editItem)
  const tone = item.status === 'saved' || item.status === 'edited' ? 'ok' : item.status === 'notSaved' || item.status === 'skipped' || item.status === 'abandoned' ? 'warn' : 'neutral'
  const owner = itemOwnerId({ approvalId }, item)

  return (
    <div className="space-y-2 border-t border-border pt-2">
      <div className="flex items-start gap-2">
        <p className="min-w-0 flex-1 text-[14.5px]">{item.label}</p>
        <Badge tone={tone}>{ITEM_STATUS_LABEL[item.status]}</Badge>
      </div>
      {item.reason && <Line tone="faint">{item.reason}</Line>}
      {item.kind === 'entry' && entryOf(item) && (
        <Line tone="faint">{entryOf(item)}</Line>
      )}
      {item.pending && <Line tone="faint">An Undo or Edit of this item was interrupted; it is settled when the scene is opened again.</Line>}
      {editing ? (
        <div className="space-y-2">
          {editing.conflict && <ConflictNote field="itemEdit" index={index} />}
          <DraftArea field="itemEdit" index={index} label="The new text" rows={4} seed={itemEditText(item)} maxLength={4000} />
          <div className="flex gap-2">
            <Button size="sm" variant="primary" disabled={!can('editItem') || editing.conflict || editing.text.trim() === ''} onClick={() => void edit(item.id, editing.text.trim())}>
              Save
            </Button>
            <Button size="sm" variant="ghost" onClick={() => removeDraft('itemEdit', index)}>
              Cancel
            </Button>
          </div>
        </div>
      ) : (
        (itemCanUndo(item) || itemCanEdit(item)) && (
          <div className="flex gap-2">
            {itemCanEdit(item) && (
              <Button size="sm" disabled={!can('editItem')} onClick={() => setDraft('itemEdit', index, itemEditText(item), { label: 'Your edit of a continuity item', ownerId: owner })}>
                Edit
              </Button>
            )}
            {itemCanUndo(item) && (
              <Button size="sm" variant="ghost" disabled={!can('undoItem')} onClick={() => void undo(item.id)}>
                Undo
              </Button>
            )}
          </div>
        )
      )}
      {item.kind === 'entry' && itemCanUndo(item) && <Line tone="faint">A new entry is edited in the story bible.</Line>}
    </div>
  )
}

/** The next scene (worked out from the outline and the list, never stored), or the way to plan the next chapter. */
function NextScene() {
  const state = useProject((s) => s.state)
  const list = useGuidedScene((s) => s.list)
  const open = useGuidedScene((s) => s.open)
  const close = useGuidedScene((s) => s.close)
  const showGuide = useGuided((s) => s.showGuide)
  const sceneId = useGuidedScene((s) => s.openId)
  const next = nextOf(state ?? null, list)
  const finished = finishedOf(state ?? null, list)
  if (!state) return null
  if (next && next.sceneId !== sceneId) {
    return (
      <Card>
        <p className="text-[15px] font-medium">Next: {sceneWhere(state.outline, next.sceneId) ?? 'the next scene'}</p>
        <Button variant="primary" className="w-full" onClick={() => void open(next.sceneId)}>
          Start this scene
        </Button>
      </Card>
    )
  }
  if (finished) return null
  return (
    <Card>
      <Line>Plan the next chapter in the chapter guide to go on.</Line>
      <Button
        className="w-full"
        onClick={() => {
          close()
          showGuide()
        }}
      >
        Open the chapter guide
      </Button>
    </Card>
  )
}

/** A new entry's name, kind and description from fter (a GuidedEntryValue, also on a not-saved row). */
function entryOf(item: GuidedContinuityItem): string | null {
  const a = item.after as Partial<GuidedEntryValue> | null
  if (!a || typeof a.name !== 'string') return null
  return [a.name, a.kind ? `(${a.kind})` : '', a.description ? `: ${a.description}` : ''].join(' ').replace(' :', ':')
}
