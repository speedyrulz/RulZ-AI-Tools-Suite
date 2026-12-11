import { useState } from 'react'
import { paragraphCount, partLabel, partRange, toLf } from '../../../lib/guidedSceneView'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { Button } from '../../ui'
import { CodeEditor } from '../CodeEditor'
import { ChangeReview } from './ChangeReview'
import { Section, TypedArea, TypedNotice } from './SceneParts'
import { VersionsPanel } from './VersionsPanel'

/** The approve conflict: the scene file changed in the Editor (or has unsaved edits there) since this draft began. */
function ApproveConflict() {
  const conflict = useGuidedScene((s) => s.conflict)
  const calling = useGuidedScene((s) => s.calling)
  const store = useGuidedScene.getState()
  if (!conflict || conflict.action !== 'approve') return null
  const off = calling > 0
  return (
    <div role="alert" className="space-y-2 rounded-xl border border-warn/30 bg-warn/10 p-3 text-[13px] text-warn-text">
      <p>{conflict.message}</p>
      {conflict.disk && (
        <>
          <p className="text-xs">The scene file now has {conflict.disk.words.toLocaleString('en-US')} words.</p>
          <pre className="max-h-40 overflow-auto rounded-lg bg-panel-2 p-2 text-xs break-words whitespace-pre-wrap text-body">{conflict.disk.text}</pre>
        </>
      )}
      <div className="flex flex-wrap gap-2">
        {conflict.disk && (
          <Button size="sm" disabled={off} onClick={() => void store.useFileText(conflict.disk!.hash)}>
            Review the file text instead
          </Button>
        )}
        {conflict.canForce && (
          <Button size="sm" variant="danger" disabled={off} onClick={() => void store.approve(true)}>
            Approve anyway: replace the file
          </Button>
        )}
        <Button size="sm" variant="ghost" onClick={() => store.clearConflict()}>
          Cancel
        </Button>
      </div>
    </div>
  )
}

/** Step 4: read the text, edit it, ask for changes (whole scene or a selected part), write it again, approve. */
export function ReviewStep() {
  const view = useGuidedScene((s) => s.view)
  const text = useGuidedScene((s) => s.text)
  const calling = useGuidedScene((s) => s.calling)
  useGuidedScene((s) => s.tick)
  const can = useSceneCan()
  const [selection, setSelection] = useState<{ from: number; to: number } | null>(null)
  const [asking, setAsking] = useState<'whole' | 'part' | null>(null)
  const store = useGuidedScene.getState()
  const ix = view?.index
  const id = ix?.activeVersion ?? null
  if (!view || !ix || !id) return null
  const off = calling > 0
  const approved = ix.approved?.versionId === id && ix.step === 'approved'
  const ready = text.versionId === id && !text.live
  const edit = store.typedState('versionEdit', id)
  const editing = edit.dirty
  const shown = editing ? edit.text : toLf(text.text)
  const part = ready && !editing ? partRange(text.text, selection && selection.from !== selection.to ? selection : null) : null
  const words = text.text.trim() ? text.text.trim().split(/\s+/).length : 0
  return (
    <div className="space-y-4">
      <Section title={approved ? 'Approved text' : 'Review the text'} hint={ready ? `${words.toLocaleString('en-US')} ${words === 1 ? 'word' : 'words'}, ${paragraphCount(text.text)} paragraphs` : 'Reading the text.'}>
        <CodeEditor
          path={`guided-version:${id}:${editing ? 'edit' : 'read'}`}
          text={shown}
          readOnly={!editing}
          prose
          onChange={(t) => store.setTyped('versionEdit', id, t)}
          onSelection={setSelection}
          className="h-96 min-h-0 overflow-hidden rounded-lg border border-border"
        />
        <TypedNotice kind="versionEdit" id={id} />
        <ApproveConflict />
        {editing ? (
          <div className="flex flex-wrap gap-2">
            <Button variant="primary" disabled={off || !can.saveVersion} onClick={() => void store.saveVersionEdit()}>
              Save as a new version
            </Button>
            <Button variant="ghost" onClick={() => store.useTheirs('versionEdit', id)}>
              Discard my edit
            </Button>
          </div>
        ) : (
          // What sceneActions refuses is not shown at all (an approved scene offers none of these).
          <div className="flex flex-wrap gap-2">
            {can.approve && (
              <Button variant="primary" disabled={off || !ready} onClick={() => void store.approve()}>
                Approve
              </Button>
            )}
            {can.saveVersion && (
              <Button disabled={off || !ready} onClick={() => store.beginVersionEdit()}>
                Edit the text
              </Button>
            )}
            {can.askForChanges && (
              <Button disabled={off || !ready} onClick={() => setAsking(asking ? null : part ? 'part' : 'whole')}>
                Ask for changes
              </Button>
            )}
            {can.writeAgain && (
              <Button disabled={off} onClick={() => setAsking(asking === 'whole' ? null : 'whole')} variant="ghost">
                Write it again
              </Button>
            )}
            {can.backToPlan && (
              <Button variant="ghost" disabled={off} onClick={() => void store.backToPlan()}>
                Back to the plan
              </Button>
            )}
          </div>
        )}
        {asking && !editing && !approved && <AskPanel mode={asking} part={part} disabled={off} onDone={() => setAsking(null)} />}
      </Section>
      {view.change && <ChangeReview change={view.change} />}
      <VersionsPanel />
    </div>
  )
}

/** The note for Ask for changes (with the selected part, if any) and the note for Write it again. */
function AskPanel({ mode, part, disabled, onDone }: { mode: 'whole' | 'part'; part: { from: number; to: number; first: number; last: number } | null; disabled: boolean; onDone: () => void }) {
  useGuidedScene((s) => s.tick)
  const id = useGuidedScene((s) => s.view?.index?.activeVersion ?? null)
  const can = useSceneCan()
  const [kind, setKind] = useState<'change' | 'again'>('change')
  const store = useGuidedScene.getState()
  if (!id) return null
  const scope: 'whole' | 'part' = mode === 'part' && part ? 'part' : 'whole'
  const noteKind = kind === 'change' ? 'changeNote' : 'againNote'
  const note = store.typed(noteKind, id)
  return (
    <div className="space-y-2 rounded-lg border border-border p-3">
      <div className="flex gap-2" role="group" aria-label="What to ask">
        <Button size="sm" variant={kind === 'change' ? 'primary' : 'secondary'} aria-pressed={kind === 'change'} onClick={() => setKind('change')}>
          Ask for changes
        </Button>
        <Button size="sm" variant={kind === 'again' ? 'primary' : 'secondary'} aria-pressed={kind === 'again'} onClick={() => setKind('again')}>
          Write it again
        </Button>
      </div>
      {kind === 'change' ? (
        <p className="text-xs text-faint">{scope === 'part' && part ? `Only the selected part will change (${partLabel(part)}).` : 'The whole scene can change. Select a part of the text first to change only that part.'}</p>
      ) : (
        <p className="text-xs text-faint">The scene is written again from the plan. This version is kept.</p>
      )}
      <TypedArea kind={noteKind} id={id} label={kind === 'change' ? 'What should change?' : 'A note for the new draft (optional)'} placeholder={kind === 'change' ? 'What should change?' : 'A note for the new draft (optional)'} />
      <div className="flex gap-2">
        <Button
          variant="primary"
          size="sm"
          disabled={disabled || (kind === 'change' ? !can.askForChanges || note.trim() === '' : !can.writeAgain)}
          onClick={() => {
            const run = kind === 'change' ? store.askForChanges(scope, scope === 'part' && part ? { from: part.from, to: part.to } : undefined) : store.writeAgain()
            void run.then(onDone)
          }}
        >
          {kind === 'change' ? 'Ask for these changes' : 'Write it again'}
        </Button>
        <Button size="sm" variant="ghost" onClick={onDone}>
          Cancel
        </Button>
      </div>
    </div>
  )
}
