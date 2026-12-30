import { useMemo } from 'react'
import { GUIDED_PHONE_UPDATE_MESSAGE } from '@shared/guided'
import {
  GUIDED_CARRY_MISSING_NOTE,
  GUIDED_CONTINUITY_DAMAGED_MESSAGE,
  GUIDED_CONTINUITY_STOPPED_NOTE,
  GUIDED_REPLACED_LABEL,
  continuityBlockedMessage,
  continuityCounts,
  continuityStatusOf,
  guidedReplacedByLine,
  type GuidedContinuityItem,
  type GuidedContinuityRecord
} from '@shared/guidedScene'
import {
  earlierKey,
  continuityGroups,
  draftKey,
  earlierOf,
  earlierStatusLabel,
  entryLine,
  itemValueLine,
  replacedBy,
  statusLabel,
  writtenBeforeOf,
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
import { Badge, Button, Sheet } from '../ui'
import { StoryFinishedSection } from './StoryFinishedSection'
import { Card, ConflictNote, DraftArea, Line, useOpenInEditor, useScene } from './SceneSheet'

/** The approved step: "Saved for continuity" with each item's Undo and Edit, then the next scene. */
export function ContinuitySection() {
  const ctx = useScene()!
  const { view, can, live } = ctx
  const ix = view.index!
  const record = view.continuity
  const status = continuityStatusOf(ix, record)
  const changedSince = !!ix.approved && view.file.hash !== ix.approved.fileHash
  const s4 = useGuidedScene((s) => s.s4)
  const reopen = useGuidedScene((s) => s.reopen)
  const updateContinuity = useGuidedScene((s) => s.updateContinuity)
  const openEarlier = useGuidedScene((s) => s.openEarlier)
  const openScene = useGuidedScene((s) => s.open)
  const earlier = earlierOf(view)
  const sceneRow = useGuidedScene((s) => s.list?.scenes[s.openId ?? ''])
  const before = view.writtenBefore ?? sceneRow?.writtenBefore ?? writtenBeforeOf(view)
  const retry = useGuidedScene((s) => s.retryContinuity)
  const stopContinuity = useGuidedScene((s) => s.stopContinuity)
  const openInEditor = useOpenInEditor()
  const counts = record ? continuityCounts(record) : null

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
            {can('updateContinuity') && (
              <>
                <Button className="w-full" variant="primary" onClick={() => void updateContinuity()}>
                  Update continuity
                </Button>
                <Line tone="faint">Uses the text in the scene file now as the approved text, and runs continuity again with Undo.</Line>
              </>
            )}
            <Button size="sm" onClick={openInEditor}>
              Open on the Write tab
            </Button>
          </>
        )}
        {can('reopen') && (
          <>
            <Button className="w-full" onClick={() => void reopen()}>
              Reopen
            </Button>
            <Line tone="faint">Continuity runs again when you approve it again.</Line>
          </>
        )}
        {!s4 && <Line tone="faint">{GUIDED_PHONE_UPDATE_MESSAGE}</Line>}
      </Card>

      {before.map((b) => (
        <Card key={b.sceneId + b.label}>
          <Line tone="faint">{b.label}</Line>
          <Button size="sm" variant="ghost" onClick={() => void openScene(b.sceneId)}>
            Open that scene
          </Button>
        </Card>
      ))}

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

      {record && status !== 'damaged' && <ContinuityItems record={record} />}
      {record && record.notes.length > 0 && (
        <Card>
          {record.notes.map((n) => (
            <Line key={n} tone="faint">
              {n}
            </Line>
          ))}
        </Card>
      )}

      {earlier.length > 0 && (
        <Card>
          <p className="text-[15px] font-medium">Earlier approvals</p>
          {earlier.map((e) => (
            <div key={e.approvalId} className="flex items-center gap-2">
              <p className="min-w-0 flex-1 text-[13.5px] text-muted">{new Date(e.at).toLocaleString()}</p>
              <Button size="sm" variant="ghost" onClick={() => void openEarlier(e.approvalId)}>
                Show
              </Button>
            </div>
          ))}
        </Card>
      )}

      <NextScene />
    </div>
  )
}

function Item({ item, index, record }: { item: GuidedContinuityItem; index: number; record: GuidedContinuityRecord }) {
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
  const owner = itemOwnerId(record, item)
  const old = replacedBy(record, item)

  return (
    <div className="space-y-2 border-t border-border pt-2">
      <div className="flex items-start gap-2">
        <p className="min-w-0 flex-1 text-[14.5px]">{item.label}</p>
        <Badge tone={tone}>{statusLabel(item.status)}</Badge>
      </div>
      {item.reason && <Line tone="faint">{item.reason}</Line>}
      {entryLine(item) && <Line tone="faint">{entryLine(item)}</Line>}
      {old && <Line tone="faint">Replaces: {itemValueLine(old)}</Line>}
      {item.status === 'replaced' && <Line tone="faint">{GUIDED_REPLACED_LABEL}</Line>}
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
                {item.replaces ? 'Undo (back to the earlier value)' : 'Undo'}
              </Button>
            )}
          </div>
        )
      )}
      {item.kind === 'entry' && itemCanUndo(item) && <Line tone="faint">A new entry is edited in the story bible.</Line>}
    </div>
  )
}

/** The record's items: This run, Kept from the earlier approval, Replaced (folded). Also shown on a reopened scene's review. */
export function ContinuityItems({ record }: { record: GuidedContinuityRecord }) {
  const setRaw = useGuidedScene((s) => s.setRaw)
  const showReply = useGuidedScene((s) => s.showReply)
  const groups = useMemo(() => continuityGroups(record), [record])
  const hasChain = groups.kept.length > 0 || groups.replaced.length > 0
  const runIds = useMemo(() => new Set(groups.run.map((x) => x.item.id)), [groups])
  const steps = useMemo(() => itemsByStep(record), [record])
  return (
    <>
      {steps
        .map((s) => ({ ...s, items: s.items.filter((x) => runIds.has(x.item.id)) }))
        .filter((s) => s.items.length > 0 || record.steps[s.step] === 'failed')
        .map((s) => (
          <Card key={s.step}>
            <div className="flex items-center gap-2">
              <h3 className="min-w-0 flex-1 text-[14.5px] font-medium">{hasChain ? `This run: ${s.title}` : s.title}</h3>
              <span className="text-[12.5px] text-faint">{s.state}</span>
            </div>
            {s.items.map(({ item, index }) => (
              <Item key={item.id} item={item} index={index} record={record} />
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
      {groups.kept.length > 0 && (
        <Card>
          <h3 className="text-[14.5px] font-medium">Kept from the earlier approval</h3>
          {groups.kept.map(({ item, index }) => (
            <Item key={item.id} item={item} index={index} record={record} />
          ))}
        </Card>
      )}
      {groups.replaced.length > 0 && (
        <Card>
          <details>
            <summary className="cursor-pointer text-[14.5px] font-medium">Replaced ({groups.replaced.length})</summary>
            <div className="mt-2 space-y-2">
              {groups.replaced.map(({ item, index }) => (
                <Item key={item.id} item={item} index={index} record={record} />
              ))}
            </div>
          </details>
        </Card>
      )}
    </>
  )
}

/** Earlier approvals: one superseded record at a time, read-only (12.5). */
export function EarlierSheet() {
  const open = useGuidedScene((s) => s.earlierOpen)
  const openEarlier = useGuidedScene((s) => s.openEarlier)
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const sceneId = useGuidedScene((s) => s.openId) ?? ''
  const view = useGuidedScene((s) => s.view)
  const record = useGuidedScene((s) => (s.earlierOpen ? s.superseded[earlierKey(folder, sceneId, s.earlierOpen)] : undefined))
  const entry = earlierOf(view).find((e) => e.approvalId === open)
  return (
    <Sheet open={open !== null && !!entry} onOpenChange={(o) => !o && void openEarlier(null)} full title="Earlier approval" description={entry ? new Date(entry.at).toLocaleString() : undefined}>
      <div className="mx-auto max-w-lg space-y-3 px-4 pb-6">
        {entry && !entry.hasRecord && <Line tone="faint">{GUIDED_CARRY_MISSING_NOTE}</Line>}
        {entry?.hasRecord && !record && <Line>Loading…</Line>}
        {record?.damaged && <Line tone="warn">{record.damaged}</Line>}
        {record?.record && (
          <>
            <Line tone="faint">{guidedReplacedByLine(new Date(record.record.supersededAt).toLocaleString())}</Line>
            {record.record.items.map((item) => (
              <div key={item.id} className="space-y-1 border-t border-border pt-2">
                <p className="text-[14.5px]">{item.label}</p>
                <Line tone="faint">{earlierStatusLabel(item.status)}</Line>
                {entryLine(item) && <Line tone="faint">{entryLine(item)}</Line>}
              </div>
            ))}
            {record.record.items.length === 0 && <Line>Nothing was saved for this approval.</Line>}
          </>
        )}
      </div>
    </Sheet>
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
  if (finished) return <StoryFinishedSection />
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
