import { Check } from 'lucide-react'
import { useEffect, useMemo } from 'react'
import { draftKey, inRange, paragraphsOf, tapParagraph, versionLabel } from '../../lib/guidedScene'
import { cn } from '../../lib/format'
import { useGuidedScene } from '../../stores/guidedScene'
import { Badge, Button } from '../ui'
import { Card, ConflictNote, DraftArea, Line, useScene } from './SceneSheet'
import { CheckList } from './CheckList'
import { Row } from './parts'

/** The review step: the active version, the versions, Approve, Edit, Ask for changes, Write it again, Change the plan. */
export function ReviewSection() {
  const ctx = useScene()!
  const { view, can } = ctx
  const folder = useGuidedScene((s) => s.folder) ?? ''
  const sceneId = useGuidedScene((s) => s.openId) ?? ''
  const texts = useGuidedScene((s) => s.texts)
  const loadText = useGuidedScene((s) => s.loadText)
  const selection = useGuidedScene((s) => s.selection)
  const setSelection = useGuidedScene((s) => s.setSelection)
  const setChangeOpen = useGuidedScene((s) => s.setChangeOpen)
  const setVersionsOpen = useGuidedScene((s) => s.setVersionsOpen)
  const editing = useGuidedScene((s) => s.drafts[draftKey(folder, sceneId, 'versionEdit', 0)])
  const changeNote = useGuidedScene((s) => s.drafts[draftKey(folder, sceneId, 'changeNote', 0)])
  const againNote = useGuidedScene((s) => s.drafts[draftKey(folder, sceneId, 'againNote', 0)])
  const setDraft = useGuidedScene((s) => s.setDraft)
  const removeDraft = useGuidedScene((s) => s.removeDraft)
  const approve = useGuidedScene((s) => s.approve)
  const saveVersion = useGuidedScene((s) => s.saveVersion)
  const askForChanges = useGuidedScene((s) => s.askForChanges)
  const writeAgain = useGuidedScene((s) => s.writeAgain)
  const backToPlan = useGuidedScene((s) => s.backToPlan)
  const picking = useGuidedScene((s) => s.picking)
  const setPicking = useGuidedScene((s) => s.setPicking)
  const cancelReopen = useGuidedScene((s) => s.cancelReopen)

  const ix = view.index!
  const meta = ix.versions.find((v) => v.id === ix.activeVersion) ?? null
  const text = ix.activeVersion ? texts[ix.activeVersion] : undefined
  useEffect(() => {
    if (ix.activeVersion && texts[ix.activeVersion] === undefined) void loadText(ix.activeVersion)
  }, [ix.activeVersion, texts, loadText])
  const paragraphs = useMemo(() => (text ? paragraphsOf(text) : []), [text])
  const planTime = meta?.planId ? ix.plans.find((p) => p.id === meta.planId)?.at : undefined
  const damagedActive = !!meta && view.damagedParts.includes(meta.id)

  return (
    <div className="space-y-4">
      {ix.reopened && (
        <Card>
          <Line>Reopened from the approval of {new Date(ix.reopened.at).toLocaleString()}. Approve to save it again; continuity then runs again with Undo.</Line>
          {can('cancelReopen') && (
            <Button className="w-full" onClick={() => void cancelReopen()}>
              Cancel reopen
            </Button>
          )}
        </Card>
      )}

      {meta ? (
        <Card>
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={meta.finish === 'stopped' ? 'warn' : 'neutral'}>{versionLabel(meta)}</Badge>
            <span className="text-[12.5px] text-faint">{meta.words.toLocaleString('en-US')} words</span>
          </div>
          {planTime && <Line tone="faint">From the plan of {new Date(planTime).toLocaleString()}</Line>}
          {meta.finish === 'stopped' && <Line tone="warn">This version was stopped or cut off. Read it, then approve it, change it or write it again.</Line>}
          <Button size="sm" variant="ghost" onClick={() => setVersionsOpen(true)}>
            Versions ({ix.versions.length})
          </Button>
        </Card>
      ) : (
        <Card>
          <Line>No version yet.</Line>
        </Card>
      )}

      {view.change && can('decideChange') && (
        <Card>
          <p className="text-[15px] font-medium">Changes are waiting</p>
          <Line>{view.change.kind === 'part' ? 'The AI changed the part you selected.' : 'The AI changed the scene.'} Nothing is applied until you decide.</Line>
          <Button variant="primary" className="w-full" onClick={() => setChangeOpen(true)}>
            Review the changes
          </Button>
        </Card>
      )}

      {damagedActive ? (
        <Card>
          <Line tone="warn">This version could not be read. Show another version.</Line>
        </Card>
      ) : editing && can('saveVersion') ? (
        <Card>
          <h2 className="text-[15px] font-medium">Edit the text</h2>
          {editing.conflict && <ConflictNote field="versionEdit" />}
          <DraftArea field="versionEdit" label="The scene text" rows={16} seed={text ?? ''} maxLength={200000} />
          <div className="flex gap-2">
            <Button variant="primary" disabled={editing.conflict || editing.text === (text ?? '') || editing.text.trim() === ''} onClick={() => void saveVersion(editing.text)}>
              Save as a new version
            </Button>
            <Button variant="ghost" onClick={() => removeDraft('versionEdit', 0)}>
              Cancel
            </Button>
          </div>
        </Card>
      ) : text === undefined ? (
        <Line>Loading the text…</Line>
      ) : (
        <>
          {picking && (
            <Line tone="faint">
              {selection ? `${selection.last - selection.first + 1} paragraph${selection.last === selection.first ? '' : 's'} selected. Tap another paragraph to widen the range, or tap again to start over.` : 'Tap the first and the last paragraph of the part you want changed.'}
            </Line>
          )}
          <article className="space-y-3 rounded-2xl border border-border bg-panel p-3 text-[15.5px] leading-relaxed" aria-label="The scene">
            {paragraphs.map((p, i) =>
              picking ? (
                <button
                  key={i}
                  id={`para-${i}`}
                  type="button"
                  aria-pressed={inRange(selection, i)}
                  className={cn('block w-full rounded-lg px-2 py-1.5 text-left whitespace-pre-wrap', inRange(selection, i) ? 'bg-accent-soft ring-1 ring-accent/60' : 'active:bg-hover')}
                  onClick={() => setSelection(tapParagraph(selection, i))}
                >
                  {inRange(selection, i) && <Check size={13} className="mr-1 inline text-accent" />}
                  {p}
                </button>
              ) : (
                <p key={i} className="whitespace-pre-wrap">
                  {p}
                </p>
              )
            )}
            {paragraphs.length === 0 && <span className="text-faint">This version has no text.</span>}
          </article>
        </>
      )}

      <CheckList />

      {(can('approve') || can('saveVersion')) && (
        <div className="space-y-2">
          {can('approve') && (
            <Button variant="primary" className="w-full" disabled={!meta || damagedActive || !!editing} onClick={() => void approve()}>
              Approve
            </Button>
          )}
          {!editing && can('saveVersion') && (
            <Button className="w-full" disabled={text === undefined || damagedActive} onClick={() => setDraft('versionEdit', 0, text ?? '', { label: 'Your edit of the scene text' })}>
              Edit
            </Button>
          )}
        </div>
      )}
      {can('askForChanges') && (
      <Card>
        <Row label="Ask for changes" hint="Say what to change. The AI shows tracked changes you accept or reject.">
          <DraftArea field="changeNote" label="What to change in the scene" rows={3} placeholder="For example: tighten the opening" />
        </Row>
        <div className="grid grid-cols-2 gap-2">
          <Button disabled={(changeNote?.text ?? '').trim() === '' || !!changeNote?.conflict || damagedActive} onClick={() => void askForChanges('whole', changeNote?.text ?? '')}>
            The whole scene
          </Button>
          <Button
            disabled={(changeNote?.text ?? '').trim() === '' || !!changeNote?.conflict || damagedActive || !selection || !picking}
            onClick={() => {
              void askForChanges('part', changeNote?.text ?? '').then((ok) => {
                if (ok) {
                  setSelection(null)
                  setPicking(false)
                }
              })
            }}
          >
            The selected part
          </Button>
        </div>
        <Button
          className="w-full"
          variant={picking ? 'secondary' : 'outline'}
          disabled={text === undefined || !!editing}
          onClick={() => {
            setPicking(!picking)
            if (picking) setSelection(null)
          }}
        >
          {picking ? 'Stop selecting a part' : 'Select a part'}
        </Button>
      </Card>
      )}

      {can('writeAgain') && (
        <Card>
          <Row label="Write it again" hint="A new version from the same plan. Add a note if you want it different.">
            <DraftArea field="againNote" label="A note for the new version" rows={2} placeholder="Optional" />
          </Row>
          <Button className="w-full" disabled={!!againNote?.conflict} onClick={() => void writeAgain(againNote?.text ?? '')}>
            Write it again
          </Button>
        </Card>
      )}

      {can('backToPlan') && (
        <Button className="w-full" variant="ghost" onClick={() => void backToPlan()}>
          Change the plan
        </Button>
      )}
    </div>
  )
}
