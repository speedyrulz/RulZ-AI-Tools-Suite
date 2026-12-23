import { FolderOpen, LoaderCircle, TriangleAlert } from 'lucide-react'
import { useEffect } from 'react'
import { invoke } from '../../../lib/api'
import { useGuided } from '../../../stores/guided'
import { useGuidedScene } from '../../../stores/guidedScene'
import { useGuidedStory } from '../../../stores/guidedStory'
import { useNovel } from '../../../stores/novel'
import { Button } from '../../ui'
import { ActGuidePane } from './ActGuidePane'
import { CanonRulesPane } from './CanonRulesPane'
import { ChapterGuide } from './ChapterGuide'
import { Checklist } from './Checklist'
import { EntryList } from './EntryList'
import { ReadyToWrite, WritePane } from './ReadyToWrite'
import { SceneLoop } from './SceneLoop'
import { WizardForm } from './WizardForm'

/** Path of guided.json with the separator the folder uses, for Show in folder. */
function guidedFilePath(folder: string): string {
  const sep = folder.includes('\\') ? '\\' : '/'
  return [folder.replace(/[\\/]+$/, ''), '.rulz', 'guided', 'guided.json'].join(sep)
}

function Centered({ children }: { children: React.ReactNode }) {
  return <div className="mx-auto flex h-full max-w-xl flex-col items-start justify-center gap-4 px-6 py-10">{children}</div>
}

/** The centre column in Guided mode: the checklist, and the open list or wizard. */
export function GuidedView() {
  const folder = useNovel((s) => s.folder)
  const blocked = useNovel((s) => s.state?.blocked ?? null)
  const loaded = useGuided((s) => s.loaded)
  const loadError = useGuided((s) => s.loadError)
  const story = useGuided((s) => s.story)
  const damaged = useGuided((s) => s.damaged)
  const pane = useGuided((s) => s.pane)

  useEffect(() => {
    if (story && !pane) useGuided.getState().ensurePane()
  }, [story, pane])

  // The scene store follows the open project; its events and list are ready before a scene is opened.
  useEffect(() => {
    void useGuidedScene.getState().init()
    void useGuidedStory.getState().init()
    useGuidedScene.getState().setShown(true)
    return () => useGuidedScene.getState().setShown(false)
  }, [])

  if (!folder) return null
  if (!loaded)
    return (
      <div className="flex h-full items-center justify-center gap-2 text-[13px] text-faint">
        <LoaderCircle size={16} className="animate-spin" aria-hidden /> Opening the guided story…
      </div>
    )
  if (damaged)
    return (
      <Centered>
        <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">The guided story file is damaged</h2>
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-danger-border bg-danger-bg px-3 py-2 text-[13px] text-danger-text">
          <TriangleAlert size={16} className="mt-0.5 shrink-0" aria-hidden /> <span>{damaged}</span>
        </div>
        <p className="text-[13px] text-muted">Nothing was changed or reset. Fix or remove the file, or keep writing in the Editor view, which works as before.</p>
        <Button onClick={() => void invoke('shell:showItem', guidedFilePath(folder))}>
          <FolderOpen size={16} aria-hidden /> Show in folder
        </Button>
      </Centered>
    )
  if (loadError)
    return (
      <Centered>
        <div role="alert" className="flex items-start gap-2 rounded-xl border border-danger-border bg-danger-bg px-3 py-2 text-[13px] text-danger-text">
          <TriangleAlert size={16} className="mt-0.5 shrink-0" aria-hidden /> <span>The guided story could not be read: {loadError}</span>
        </div>
        <Button onClick={() => void useGuided.getState().refresh()}>Try again</Button>
      </Centered>
    )
  if (!story)
    return (
      <Centered>
        <h2 className="font-[family-name:var(--font-display)] text-lg font-semibold">This is not a guided story yet</h2>
        <p className="text-[13px] text-muted">
          A guided story builds your story bible with short forms and AI help, step by step. Your files stay plain Markdown. Entries you already have are sorted into the forms; nothing is rewritten until you press Save in one.
        </p>
        <Button variant="primary" disabled={!!blocked} onClick={() => void useGuided.getState().startGuided()}>
          Make this a guided story
        </Button>
        {blocked && <p className="text-xs text-faint">The project is read-only until its project file is fixed.</p>}
      </Centered>
    )
  return (
    <div className="flex h-full min-h-0">
      <Checklist />
      <div className="min-w-0 flex-1">
        {pane?.kind === 'list' && (
          <div className="h-full overflow-y-auto">
            <EntryList template={pane.template} />
          </div>
        )}
        {pane?.kind === 'wizard' && <WizardForm key={pane.key} draftKey={pane.key} />}
        {pane?.kind === 'chapters' && <ChapterGuide />}
        {pane?.kind === 'canon' && <CanonRulesPane />}
        {pane?.kind === 'acts' && <ActGuidePane />}
        {pane?.kind === 'ready' && <ReadyToWrite />}
        {pane?.kind === 'write' && <WritePane />}
        {pane?.kind === 'scene' && (
          <div className="h-full overflow-y-auto">
            <SceneLoop key={pane.sceneId} sceneId={pane.sceneId} />
          </div>
        )}
      </div>
    </div>
  )
}
