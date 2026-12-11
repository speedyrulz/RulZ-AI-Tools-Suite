import { useEffect } from 'react'
import { GUIDED_SCENE_HAS_TEXT_MESSAGE } from '@shared/guidedScene'
import { locationLabel, sceneLocation } from '../../../lib/guidedSceneView'
import { useGuided } from '../../../stores/guided'
import { useNovel } from '../../../stores/novel'
import { useGuidedScene, useSceneCan } from '../../../stores/guidedScene'
import { Button } from '../../ui'
import { ApprovedActions } from './ApprovedActions'
import { ContinuityPanel } from './ContinuityPanel'
import { DraftView } from './DraftView'
import { PlanCard } from './PlanCard'
import { QaStep } from './QaStep'
import { ReviewStep } from './ReviewStep'
import { SceneHeader } from './SceneHeader'
import { StoryFinished } from './StoryFinished'
import { Orphans, Section, SceneBanner } from './SceneParts'

/** Not started: ask questions, or (a scene that already has text) review that text first. */
function StartPanel({ sceneId }: { sceneId: string }) {
  const view = useGuidedScene((s) => s.view)
  const calling = useGuidedScene((s) => s.calling)
  const can = useSceneCan()
  const store = useGuidedScene.getState()
  if (!view) return null
  const off = calling > 0
  const hasText = view.file.words > 0
  return (
    <Section title={hasText ? `${GUIDED_SCENE_HAS_TEXT_MESSAGE} (${view.file.words.toLocaleString('en-US')} words)` : 'Start this scene'} hint={hasText ? 'You can review it here, keep working on it in the Editor, or start the questions anyway.' : 'A few questions, a plan, then the text.'}>
      <div className="flex flex-wrap gap-2">
        {hasText && (
          <Button variant="primary" disabled={off || !can.reviewFileText} onClick={() => void store.reviewFileText()}>
            Review the text it has
          </Button>
        )}
        {hasText && (
          <Button onClick={() => void useGuided.getState().openInEditor(sceneId)}>Open in the Editor</Button>
        )}
        <Button variant={hasText ? 'ghost' : 'primary'} disabled={off || !can.startQuestions} onClick={() => void store.startQuestions()}>
          {hasText ? 'Start questions anyway' : 'Start questions'}
        </Button>
        <Button variant="ghost" disabled={off || !can.skipQuestions} onClick={() => void store.skipQuestions()}>
          Skip questions
        </Button>
      </div>
    </Section>
  )
}

/** Write this scene (or the import) found the outline or the file changed: say so and let the author go on. */
function WriteConflict() {
  const conflict = useGuidedScene((s) => s.conflict)
  const calling = useGuidedScene((s) => s.calling)
  const store = useGuidedScene.getState()
  if (!conflict || (conflict.action !== 'write' && conflict.action !== 'import' && conflict.action !== 'update')) return null
  return (
    <div role="alert" className="space-y-2 rounded-xl border border-warn/30 bg-warn/10 p-3 text-[13px] text-warn-text">
      <p>{conflict.message}</p>
      {conflict.outline && (
        <div className="grid gap-2 text-xs sm:grid-cols-2">
          <div>
            <p className="font-medium">The plan would write</p>
            <pre className="max-h-32 overflow-auto rounded-lg bg-panel-2 p-2 break-words whitespace-pre-wrap text-body">{conflict.outline.plan}</pre>
          </div>
          <div>
            <p className="font-medium">The outline holds now</p>
            <pre className="max-h-32 overflow-auto rounded-lg bg-panel-2 p-2 break-words whitespace-pre-wrap text-body">{conflict.outline.now || '(empty)'}</pre>
          </div>
        </div>
      )}
      <div className="flex gap-2">
        {conflict.action === 'update' && (
          <Button size="sm" variant="primary" disabled={calling > 0} onClick={() => void store.reload()}>
            Read the scene again
          </Button>
        )}
        {conflict.action === 'write' && (
          <Button size="sm" variant="primary" disabled={calling > 0} onClick={() => void store.writeScene()}>
            Write this scene anyway
          </Button>
        )}
        <Button size="sm" variant="ghost" onClick={() => store.clearConflict()}>
          Cancel
        </Button>
      </div>
    </div>
  )
}

/** After approval: the next scene, or the end of the planned chapters. */
function NextSceneCard({ current }: { current: string }) {
  const list = useGuidedScene((s) => s.list)
  const outline = useNovel((s) => s.state?.outline ?? null)
  if (!list) return null
  const next = list.next && list.next.sceneId !== current ? list.next : null
  const loc = next ? sceneLocation(outline, next.sceneId) : null
  return (
    <>
    {!next && list.finished && <StoryFinished />}
    <Section title={next ? 'Next scene' : list.finished ? 'Every planned scene is approved' : 'Next scene'}>
      {next && loc ? (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[13px]">
            {locationLabel(loc)}: {loc.title}
          </span>
          <Button size="sm" variant="primary" onClick={() => useGuided.getState().openScene(next.sceneId)}>
            Start the next scene
          </Button>
        </div>
      ) : list.finished ? (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[13px] text-muted">Plan the next chapter in the Chapter guide to keep going.</span>
          <Button size="sm" onClick={() => useGuided.getState().openChapters()}>
            Open the Chapter guide
          </Button>
        </div>
      ) : (
        <p className="text-[13px] text-muted">The next scene cannot be chosen: a scene&apos;s guided file is damaged. Open the Chapter guide to find it.</p>
      )}
    </Section>
    </>
  )
}

function Body({ sceneId }: { sceneId: string }) {
  const view = useGuidedScene((s) => s.view)
  const job = useGuidedScene((s) => s.job)
  const calling = useGuidedScene((s) => s.calling)
  const can = useSceneCan()
  const store = useGuidedScene.getState()
  if (!view) return null
  if (view.damaged) {
    return (
      <Section title="This scene's guided file is damaged" hint="Nothing was changed. You can still write this scene in the Editor.">
        <p className="text-[13px] text-danger-text">{view.damaged}</p>
        <div className="flex gap-2">
          <Button onClick={() => void useGuided.getState().openInEditor(sceneId)}>Open in the Editor</Button>
        </div>
      </Section>
    )
  }
  const ix = view.index
  if (!ix) return <StartPanel sceneId={sceneId} />
  switch (ix.step) {
    case 'questions':
      return <QaStep />
    case 'plan':
      return <PlanCard />
    case 'drafting':
      return (
        <div className="space-y-3">
          <DraftView />
          {!job && (
            <div className="flex flex-wrap gap-2">
              <Button variant="primary" disabled={calling > 0 || !can.writeScene} onClick={() => void store.writeScene()}>
                Write this scene
              </Button>
              <Button variant="ghost" disabled={calling > 0 || !can.backToPlan} onClick={() => void store.backToPlan()}>
                Back to the plan
              </Button>
            </div>
          )}
        </div>
      )
    case 'review':
      return <ReviewStep />
    case 'approved':
      return (
        <div className="space-y-4">
          <ReviewStep />
          <ApprovedActions sceneId={sceneId} />
          <ContinuityPanel />
          <NextSceneCard current={sceneId} />
        </div>
      )
  }
  return null
}

/** The scene loop of one scene (11.7): header, steps, panels. Everything it shows comes from the scene store. */
export function SceneLoop({ sceneId }: { sceneId: string }) {
  const open = useGuidedScene((s) => s.open)
  const view = useGuidedScene((s) => s.view)
  const loading = useGuidedScene((s) => s.loading)
  const loadError = useGuidedScene((s) => s.loadError)
  useEffect(() => {
    void useGuidedScene.getState().openScene(sceneId)
  }, [sceneId])
  const ready = open?.sceneId === sceneId && view?.sceneId === sceneId
  return (
    <div className="mx-auto w-full max-w-3xl space-y-4 p-4">
      <SceneHeader sceneId={sceneId} />
      <SceneBanner />
      <Orphans />
      <WriteConflict />
      {loadError && !ready && (
        <div role="alert" className="space-y-2 text-[13px] text-danger-text">
          <p>{loadError}</p>
          <Button size="sm" onClick={() => void useGuidedScene.getState().openScene(sceneId)}>
            Try again
          </Button>
        </div>
      )}
      {loading && !ready && !loadError && <p className="text-[13px] text-muted">Opening the scene.</p>}
      {ready && <Body sceneId={sceneId} />}
    </div>
  )
}
