import { approvedActions, writtenBeforeLines } from '../../../lib/guidedSceneView'
import { useGuided } from '../../../stores/guided'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { Button } from '../../ui'
import { Section } from './SceneParts'

/**
 * After approval (12.2, 12.4): Reopen (back to Review, the approval is kept until the next Approve), and, when the scene file
 * was changed after approval, Update continuity and Open in the Editor. Only what sceneActions allows is shown.
 */
export function ApprovedActions({ sceneId }: { sceneId: string }) {
  const view = useGuidedScene((s) => s.view)
  const calling = useGuidedScene((s) => s.calling)
  const can = useSceneCan()
  const store = useGuidedScene.getState()
  const a = approvedActions(view, can)
  const before = writtenBeforeLines(view)
  if (!view?.index?.approved) return null
  if (!a.reopen && !a.updateContinuity && !a.openInEditor && before.length === 0) return null
  const off = calling > 0
  return (
    <Section title="This scene" hint={a.changed ? 'The scene file was changed after it was approved.' : undefined}>
      {before.map((b) => (
        <p key={b.sceneId} className="text-[13px] text-muted">
          {b.line}
        </p>
      ))}
      {a.emptyLine && (
        <p role="status" className="text-[13px] text-warn-text">
          {a.emptyLine}
        </p>
      )}
      <div className="flex flex-wrap gap-2">
        {a.updateContinuity && (
          <Button variant="primary" disabled={off} onClick={() => void store.updateContinuity()}>
            Update continuity
          </Button>
        )}
        {a.openInEditor && <Button onClick={() => void useGuided.getState().openInEditor(sceneId)}>Open in the Editor</Button>}
        {a.reopen && (
          <Button variant="ghost" disabled={off} onClick={() => void store.reopen()}>
            Reopen
          </Button>
        )}
      </div>
    </Section>
  )
}
